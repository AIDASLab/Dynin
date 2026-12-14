#!/usr/bin/env python3
"""Desktop controls for selecting a detected object and sending it to the tray."""

import json
from collections import Counter
import os
import shlex
from pathlib import Path
import subprocess
from threading import Thread
from uuid import uuid4

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, GLib, Gtk


APP_ID = "io.dynin.RobotPickPlace"
PROJECT = Path(__file__).resolve().parent


class PickPlace(Gtk.Application):
    def __init__(self):
        super().__init__(application_id=APP_ID)
        self.window = None
        self.process = None
        self.output = None
        self.ready = False
        self.closing = False
        self.stderr = ""
        self.placed = 0
        self.switches = {}
        self.overview_visible = False
        self.overview_objects = []
        self.placement_finished = False
        self.scan_label_source = None
        self.overview_scan_id = None

    def do_activate(self):
        if self.window is not None:
            self.window.present()
            return
        provider = Gtk.CssProvider()
        provider.load_from_data(b"""
            .title { font-size: 26px; font-weight: 700; }
            .object { font-size: 17px; font-weight: 600; }
            .result { font-weight: 600; }
            .failure { color: #b44b33; }
            row { border-bottom: 1px solid alpha(@theme_fg_color, .15); }
        """)
        Gtk.StyleContext.add_provider_for_screen(
            Gdk.Screen.get_default(), provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
        )

        self.window = Gtk.ApplicationWindow(application=self, title="Robot Pick & Place")
        self.window.set_default_size(530, 520)
        self.window.connect("delete-event", self.request_close)
        self.window.connect("map-event", self.on_window_mapped)
        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=15, margin=22)
        self.window.add(content)

        title = Gtk.Label(label="Robot Pick & Place", xalign=0)
        title.get_style_context().add_class("title")
        content.pack_start(title, False, False, 0)

        buttons = Gtk.Box(spacing=10)
        self.start_button = self.button("Start CaP", self.start_session, buttons)
        self.start_button.get_style_context().add_class("suggested-action")
        self.refresh_button = self.button("Rescan", self.refresh, buttons)
        self.end_button = self.button("End session", self.end_session, buttons)
        self.held_button = self.button("Place held object", self.place_held, buttons)
        content.pack_start(buttons, False, False, 0)

        self.status = Gtk.Label(xalign=0)
        self.status.set_line_wrap(True)
        self.status.set_max_width_chars(65)
        self.status.set_selectable(True)
        content.pack_start(self.status, False, False, 0)

        self.result = Gtk.Label(xalign=0)
        self.result.get_style_context().add_class("result")
        self.result.set_line_wrap(True)
        content.pack_start(self.result, False, False, 0)

        self.objects = Gtk.ListBox(selection_mode=Gtk.SelectionMode.NONE)
        empty = Gtk.Label(label="Objects will appear here after scanning.", margin=30)
        empty.show()
        self.objects.set_placeholder(empty)
        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroller.set_shadow_type(Gtk.ShadowType.IN)
        scroller.add(self.objects)
        content.pack_start(scroller, True, True, 0)
        self.set_status("Clear the robot workspace, then start a scan.")
        self.sync_buttons()
        self.window.show_all()

    @staticmethod
    def on_window_mapped(_window, _event):
        print("Robot Pick & Place window mapped", flush=True)
        return False

    @staticmethod
    def button(label, callback, container):
        button = Gtk.Button(label=label)
        button.connect("clicked", callback)
        container.pack_start(button, False, False, 0)
        return button

    def set_status(self, text, error=False):
        self.status.set_text(text)
        context = self.status.get_style_context()
        if error:
            context.add_class("failure")
        else:
            context.remove_class("failure")

    def sync_buttons(self):
        active = self.process is not None
        self.start_button.set_sensitive(not active)
        self.held_button.set_sensitive(not active)
        self.refresh_button.set_sensitive(self.ready)
        self.end_button.set_sensitive(self.ready)
        self.objects.set_sensitive(self.ready)
        if self.ready or not active:
            for switch in self.switches.values():
                switch.set_active(False)

    def show_inventory(self, objects):
        self.switches.clear()
        for child in self.objects.get_children():
            self.objects.remove(child)
        for obj in objects:
            if not isinstance(obj, dict) or not isinstance(obj.get("id"), int):
                continue
            object_id = obj["id"]
            label = str(obj.get("label") or f"Object {object_id}")
            count = obj.get("candidates", 0)
            locate = obj.get("locate", False)
            pickable = locate or (isinstance(count, int) and count > 0)

            row = Gtk.ListBoxRow(activatable=False)
            content = Gtk.Box(spacing=12, margin=12)
            name = Gtk.Label(label=label, xalign=0)
            name.get_style_context().add_class("object")
            name.set_line_wrap(True)
            content.pack_start(name, True, True, 0)
            switch = Gtk.Switch(valign=Gtk.Align.CENTER, sensitive=pickable)
            switch.get_accessible().set_name(f"{'Check and pick' if locate else 'Pick'} {label}")
            if locate:
                switch.set_tooltip_text("Check this object with the wrist camera, then pick if a safe grasp is confirmed")
            elif not pickable:
                switch.set_tooltip_text("No feasible grasp")
            switch.connect("notify::active", self.pick, object_id, label)
            content.pack_end(switch, False, False, 0)
            row.add(content)
            self.objects.add(row)
            self.switches[object_id] = switch
        self.objects.show_all()

    def with_unverified_objects(self, objects, locate_ids=()):
        if self.overview_objects:
            verified = {item.get("overview_id"): item for item in objects if item.get("candidates", 0) > 0}
            return [
                {**verified[item["id"]], "label": item["label"]} if item["id"] in verified else
                {**item, "locate": item["id"] in locate_ids}
                for item in self.overview_objects
            ]
        available = Counter(str(item.get("base_label", item.get("label", ""))).casefold() for item in objects)
        pending = []
        for item in self.overview_objects:
            label = str(item.get("base_label", item.get("label", ""))).casefold()
            if available[label]:
                available[label] -= 1
            else:
                pending.append({**item, "locate": item["id"] in locate_ids})
        return objects + pending

    def place_held(self, button):
        self.start_session(button, place_held=True)

    def start_session(self, _button, *, place_held=False):
        if self.process is not None:
            return
        self.output = (PROJECT / "runs" / f"desktop-{uuid4().hex[:10]}").resolve()
        self.overview_visible = False
        self.overview_objects.clear()
        self.placement_finished = False
        self.scan_label_source = None
        self.overview_scan_id = None
        self.show_inventory([])
        self.placed = 0
        self.result.set_text("")
        self.stderr = ""
        self.set_status("Checking the tray for the held object…" if place_held else
                        "Scanning the work surface with the fixed camera…")
        env = os.environ.copy()
        model_python = Path.home() / "tabletop-cap-models" / ".venv" / "bin" / "python"
        grasp_models = Path.home() / "tabletop-cap-models" / "grconv-bench"
        checkpoint = grasp_models / "grconvnet-cornell-rgbd-ch16.state.pt"
        command = [str(model_python), "-u", str(PROJECT / "cap.py"), "--output", str(self.output)]
        command.extend(("--place-held",) if place_held else ("--interactive", "--recognize"))
        if not place_held and checkpoint.is_file():
            command.extend(("--backend", shlex.join([
                str(model_python), str(PROJECT / "grasp_backend.py"), "grconvnet", "--repo",
                str(grasp_models), "--checkpoint", str(checkpoint), "--limit", "12",
            ])))
        if not place_held and (Path.home() / "tabletop-cap-models" / "gpu-link" / "enabled").is_file():
            command.extend(("--gpu-backend", shlex.join([
                str(model_python), str(PROJECT / "grasp_backend.py"), "graspgenx",
                "--server", "tcp://127.0.0.1:15556", "--gripper", "robotiq_2f_85",
                "--tcp-offset-m", "0.136", "--timeout-ms", "2300", "--limit", "64",
            ])))
        cloth_worker = os.environ.get("CAP_CLOTH_BACKEND", "").strip()
        if not place_held and cloth_worker:
            command.extend(("--cloth-backend", cloth_worker))
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="6", MKL_NUM_THREADS="6")
        try:
            process = subprocess.Popen(
                command,
                cwd=PROJECT,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except OSError as error:
            self.set_status(str(error), error=True)
            return
        self.process = process
        self.sync_buttons()
        Thread(target=self.read_stderr, args=(process,), daemon=True).start()
        Thread(target=self.read_stdout, args=(process,), daemon=True).start()

    def read_stderr(self, process):
        with process.stderr as stream:
            for line in stream:
                GLib.idle_add(self.on_stderr, process, line.strip())

    def on_stderr(self, process, line):
        if process is self.process and line:
            self.stderr = line
        return GLib.SOURCE_REMOVE

    def read_stdout(self, process):
        with process.stdout as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict):
                    GLib.idle_add(self.on_event, process, record)
        GLib.idle_add(self.on_exit, process, process.wait())

    def on_event(self, process, record):
        if process is not self.process:
            return GLib.SOURCE_REMOVE
        event = record.get("event")
        if event in ("overview-inventory", "overview-update", "inventory"):
            scan_id = record.get("scan_id")
            if event == "overview-update" and scan_id != self.overview_scan_id:
                return GLib.SOURCE_REMOVE
            objects = record.get("objects", [])
            self.overview_visible = event != "inventory"
            objects = objects if isinstance(objects, list) else []
            if self.overview_visible:
                self.overview_scan_id = scan_id
                self.overview_objects = [
                    {**item, "id": item["id"] if scan_id is not None else -index, "candidates": 0}
                    for index, item in enumerate(objects, 1)
                    if isinstance(item, dict)
                ]
                self.show_inventory(self.overview_objects)
                if record.get("source"):
                    self.scan_label_source = record["source"]
                if self.ready and not self.result.get_text():
                    self.show_scan_status()
                elif event == "overview-inventory" and scan_id is None:
                    self.set_status("Objects seen. Checking grasp positions before enabling the switches…")
            else:
                confirmed = [item for item in objects if isinstance(item, dict)]
                retired = set(record.get("retired_overview_ids", []))
                self.overview_objects = [item for item in self.overview_objects if item["id"] not in retired]
                self.show_inventory(self.with_unverified_objects(confirmed, set(record.get("locate_ids", []))))
        elif event == "naming-objects":
            self.set_status("Naming the objects in this scan…")
        elif event == "scan-label-source":
            self.scan_label_source = record.get("source")
        elif event == "awaiting-selection":
            self.ready = True
            self.sync_buttons()
            pickable = any(switch.get_sensitive() for switch in self.switches.values())
            if self.placement_finished:
                self.set_status("Placement complete. Choose the next object." if pickable else
                                "Placement complete. No other pickable objects remain in this scan.")
                self.placement_finished = False
            elif not self.result.get_text():
                self.show_scan_status()
        elif event == "scanning-view":
            if not self.overview_visible:
                self.set_status(f"Scanning viewpoint {record.get('view')} of {record.get('total')}…")
        elif event == "inspecting-selection":
            self.set_status(f"Checking grasp position for {record.get('label', 'the selected object')}…")
        elif event == "tray-overhead-ready":
            self.set_status("Tray confirmed. Will release above the tray.")
        elif event == "placement-unconfirmed":
            self.placement_finished = True
            self.result.set_text("Released above tray. Landing could not be verified on camera.")
        elif event == "placed-and-verified":
            self.placed += 1
            self.placement_finished = True
            self.result.set_text(f"Placed and verified in tray · {self.placed} this session")
            self.set_status("Placement verified. Updating the object list…")
        elif event == "rejected":
            self.set_status("Checking another grasp…")
        elif event in ("error", "failed", "pick-failed", "selection-error"):
            detail = record.get("reason") or record.get("error") or record.get("message") or "The action failed."
            self.result.set_text(str(detail))
            self.set_status(str(detail), error=True)
        elif event in ("recognizing", "checking-tray", "attempt", "grasp-missed", "lift-verified", "released"):
            progress = {
                "checking-tray": "Checking available space in the tray…",
                "recognizing": "Recognizing objects locally…",
                "attempt": "Trying a grasp…",
                "grasp-missed": "Grasp missed. Checking the next candidate…",
                "lift-verified": "Grasp verified. Moving to the tray…",
                "released": "Gripper released. Verifying the tray…",
            }
            self.set_status(progress[event])
        return GLib.SOURCE_REMOVE

    def show_scan_status(self):
        if not any(switch.get_sensitive() for switch in self.switches.values()):
            self.set_status("No selectable objects found in this scan.")
        elif self.scan_label_source == "gpt":
            self.set_status("Scan complete · GPT names. Choose an object.")
        elif self.scan_label_source == "missing-key":
            self.set_status("Scan complete · Local names. GPT API key is missing.")
        elif self.scan_label_source:
            self.set_status("Scan complete · Local names. GPT naming was unavailable.")
        elif self.overview_scan_id is not None:
            self.set_status("Choose an object. GPT names will update when ready.")
        else:
            self.set_status("Scan complete. Choose an object.")

    def on_exit(self, process, returncode):
        if process is not self.process:
            return GLib.SOURCE_REMOVE
        self.process = None
        self.ready = False
        self.sync_buttons()
        if self.closing:
            self.window.destroy()
        elif returncode:
            self.set_status(self.result.get_text() or self.stderr or f"CaP session ended with error {returncode}.", error=True)
        elif self.placement_finished:
            self.set_status("Placement verified. Start CaP when ready to scan." if self.placed else
                            "Release complete. Start CaP when ready to scan.")
        else:
            self.set_status("Session ended. Start CaP to scan again.")
        return GLib.SOURCE_REMOVE

    def send(self, record, status):
        if not self.ready or self.process is None:
            return
        self.ready = False
        self.sync_buttons()
        self.set_status(status)
        try:
            self.process.stdin.write(json.dumps(record) + "\n")
            self.process.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as error:
            self.set_status(str(error), error=True)

    def pick(self, switch, _property, object_id, label):
        if not switch.get_active():
            return
        if not self.ready or not switch.get_sensitive():
            switch.set_active(False)
            return
        self.result.set_text("")
        self.send({"pick": object_id}, f"Picking {label}…")

    def refresh(self, _button):
        self.overview_visible = False
        self.overview_objects.clear()
        self.scan_label_source = None
        self.overview_scan_id = None
        self.result.set_text("")
        self.show_inventory([])
        self.send({"rescan": True}, "Rescanning the work surface…")

    def end_session(self, _button):
        self.send({"quit": True}, "Ending the session…")

    def request_close(self, _window, _event):
        if self.process is None:
            return False
        if self.ready:
            self.closing = True
            self.end_session(None)
        else:
            self.set_status("Wait for the current robot action or scan to finish before closing.")
        return True


if __name__ == "__main__":
    raise SystemExit(PickPlace().run(None))
