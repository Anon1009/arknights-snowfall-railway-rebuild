"""Always-on-top status display and controls for the Windows planner."""

import argparse
import ctypes
import threading
import tkinter as tk
from contextlib import redirect_stderr, redirect_stdout
from queue import Empty, SimpleQueue
from ctypes import wintypes
from pathlib import Path


from rebuild_app import asset_path
BACKGROUND = "#151b26"
FOREGROUND = "#ecf2fc"
ERROR_COLOR = "#ff858b"
ERROR_PREFIX = "【错误】"
FONT = ("Microsoft YaHei UI", 10)
PANEL_WIDTH = 520
PANEL_HEIGHT = 390
PANEL_X, PANEL_Y = 28, 132
MAX_LOG_LINES = 250
STOP_SHORTCUT = "Ctrl+Shift+F10"


class LogStream:
    def __init__(self, messages):
        self.messages = messages
        self.pending = ""

    def write(self, text):
        self.pending += text
        *lines, self.pending = self.pending.split("\n")
        for line in lines:
            if line.startswith(("【", "已停止", "已点击最后", "图像识别需要依赖")):
                self.messages.put(line)
        return len(text)

    def flush(self):
        pass


def listen_for_stop(user, pressed, closed, ready, registered):
    message = wintypes.MSG()
    # Register on this thread so the shortcut also works with the game focused.
    if not user.RegisterHotKey(None, 1, 0x4006, 0x79):
        ready.set()
        return
    registered.set()
    ready.set()
    try:
        while not closed.wait(0.025):
            if user.PeekMessageW(ctypes.byref(message), None, 0x0312, 0x0312, 1):
                pressed.set()
    finally:
        user.UnregisterHotKey(None, 1)


class Overlay:
    def __init__(self, game):
        self.game = game.resolve()
        self.user = ctypes.WinDLL("user32", use_last_error=True)
        self.user.SetProcessDPIAware()
        self.user.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
        self.user.GetAncestor.restype = wintypes.HWND
        self.user.GetWindowLongW.argtypes = (wintypes.HWND, ctypes.c_int)
        self.user.SetWindowLongW.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_long)
        self.user.SetWindowDisplayAffinity.argtypes = (wintypes.HWND, wintypes.DWORD)
        self.root = tk.Tk()
        self.root.withdraw()
        self.messages_queue = SimpleQueue()
        self.stop = threading.Event()
        self.launch = None
        self.result_message = ""
        self.stop_key = threading.Event()
        self.closed = threading.Event()
        ready = threading.Event()
        registered = threading.Event()
        threading.Thread(target=listen_for_stop,
                         args=(self.user, self.stop_key, self.closed, ready, registered),
                         daemon=True).start()
        ready.wait(0.25)
        self.header = tk.StringVar(value="火车站重建 · 待开启")
        panel = self.window(PANEL_WIDTH, PANEL_HEIGHT, PANEL_X, PANEL_Y)
        self.header_label = tk.Label(panel, textvariable=self.header, bg=BACKGROUND, fg=FOREGROUND,
                                     font=("Microsoft YaHei UI", 11, "bold"), anchor="w")
        self.header_label.pack(fill="x", padx=12, pady=(10, 5))
        self.messages = tk.Text(panel, bg=BACKGROUND, fg=FOREGROUND, font=FONT,
                                wrap="char", spacing3=4, state="disabled",
                                takefocus=False, borderwidth=0, highlightthickness=0)
        self.messages.tag_configure("error", foreground=ERROR_COLOR)
        self.messages.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        footer = tk.Frame(panel, bg="#202b3b")
        footer.pack(side="bottom", fill="x", before=self.messages)
        self.shortcut_hint = (f"中断  {STOP_SHORTCUT}"
                              if registered.is_set() else "备用中断  F12")
        tk.Label(footer, text=self.shortcut_hint, bg="#202b3b", fg=FOREGROUND,
                 font=("Microsoft YaHei UI", 10, "bold"), anchor="w").pack(fill="x", padx=12, pady=5)
        self.show_messages(["进入小游戏画面后，点击「开启」。"])
        self.start_button = self.button("开启", self.start, PANEL_X)
        self.stop_button = self.button("退出", self.interrupt, PANEL_X + 83)
        self.root.update_idletasks()
        self.handles = tuple(self.set_style(window, window == panel) for window in
                             (panel, self.start_button.winfo_toplevel(), self.stop_button.winfo_toplevel()))
        self.root.bind("<Destroy>", self.on_destroy, add="+")
        self.root.after(200, self.poll)
        self.root.after(35, self.poll_stop_key)

    def on_destroy(self, event):
        if event.widget is self.root:
            self.closed.set()

    def poll_stop_key(self):
        if self.stop_key.is_set():
            self.stop_key.clear()
            if self.launch is not None:
                self.interrupt()
        self.root.after(35, self.poll_stop_key)

    def window(self, width, height, x, y):
        window = tk.Toplevel(self.root, bg=BACKGROUND)
        window.overrideredirect(True)
        window.geometry(f"{width}x{height}+{x}+{y}")
        window.attributes("-topmost", True)
        window.attributes("-alpha", 0.84)
        return window

    def button(self, label, action, x):
        window = self.window(75, 32, x, PANEL_Y + PANEL_HEIGHT + 8)
        button = tk.Button(window, text=label, command=action, font=FONT, takefocus=False,
                           bg=BACKGROUND, fg=FOREGROUND, activebackground="#35455c",
                           activeforeground=FOREGROUND, disabledforeground="#91a0b6", relief="flat")
        button.pack(fill="both", expand=True)
        return button

    def set_style(self, window, click_through):
        handle = self.user.GetAncestor(window.winfo_id(), 2)
        style = self.user.GetWindowLongW(handle, -20)
        # Tool window, no activation, layered. Only the read-only panel is click-through.
        flags = 0x80 | 0x08000000 | 0x00080000 | (0x20 if click_through else 0)
        self.user.SetWindowLongW(handle, -20, style | flags)
        if not self.user.SetWindowDisplayAffinity(handle, 0x11):
            raise OSError("Windows 无法把日志窗排除在游戏截图外")
        return handle

    def show_messages(self, messages, clear=False):
        if not messages:
            return
        self.messages.configure(state="normal")
        if clear:
            self.messages.delete("1.0", "end")
        for message in messages:
            if message.startswith(ERROR_PREFIX):
                self.messages.insert("end", message + "\n", ("error",))
            else:
                self.messages.insert("end", message + "\n", ())
        line_count = int(self.messages.index("end-1c").split(".")[0]) - 1
        if line_count > MAX_LOG_LINES:
            self.messages.delete("1.0", f"{line_count - MAX_LOG_LINES + 1}.0")
        self.messages.configure(state="disabled")
        self.messages.see("end")

    def start(self):
        self.user.FindWindowW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR)
        self.user.FindWindowW.restype = wintypes.HWND
        if not self.user.FindWindowW(None, "明日方舟"):
            self.fail("启动未完成", "请先打开明日方舟客户端。")
            return
        if not ctypes.windll.shell32.IsUserAnAdmin():
            self.fail("启动失败", "请以管理员权限启动程序。")
            return
        self.stop.clear()
        self.result_message = ""
        self.header.set("正在启动")
        self.header_label.configure(fg=FOREGROUND)
        self.show_messages(["正在启动自动点击。"], clear=True)
        self.start_button.configure(state="disabled")
        self.stop_button.configure(text="中断", state="normal")
        self.launch = threading.Thread(target=self.run_worker, daemon=True)
        self.launch.start()

    def run_worker(self):
        from rebuild_planner import run_automatic

        stream = LogStream(self.messages_queue)
        with redirect_stdout(stream), redirect_stderr(stream):
            try:
                run_automatic(self.game, self.stop)
            except KeyboardInterrupt:
                print("已停止。")
            except Exception as exc:
                print(f"【错误】{exc}")
            finally:
                print("【结束】")

    def interrupt(self):
        if self.launch is None:
            self.root.destroy()
        else:
            self.stop.set()
            self.header.set("正在中断")
            self.stop_button.configure(state="disabled")

    def finish(self, message=None):
        self.launch = None
        if message:
            self.header.set(message)
        self.start_button.configure(state="normal")
        self.stop_button.configure(text="退出", state="normal")

    def fail(self, title, detail):
        self.finish(title)
        self.header_label.configure(fg=ERROR_COLOR)
        self.show_messages([ERROR_PREFIX + detail])

    def update_log(self):
        lines = []
        while True:
            try:
                lines.append(self.messages_queue.get_nowait())
            except Empty:
                break
        messages = []
        for line in lines:
            if line.startswith("【进度】") and not self.stop.is_set():
                self.header.set(line.removeprefix("【进度】"))
            elif line.startswith("【日志】"):
                messages.append(line.removeprefix("【日志】"))
            elif line.startswith(("已停止：", "图像识别需要依赖", ERROR_PREFIX)):
                self.result_message = ERROR_PREFIX + line.removeprefix(ERROR_PREFIX)
            elif line.startswith(("已停止", "已点击最后", "结算画面")) and not self.result_message.startswith(ERROR_PREFIX):
                self.result_message = line
        if "【结束】" in lines:
            self.show_messages(messages)
            if self.result_message.startswith(ERROR_PREFIX):
                self.fail("出错停止", self.result_message.removeprefix(ERROR_PREFIX))
                return
            if self.result_message:
                self.show_messages([self.result_message])
            stopped = self.stop.is_set() or self.result_message == "已停止。"
            self.finish("已中断" if stopped else "已结束")
            return
        self.show_messages(messages)

    def poll(self):
        if self.launch is not None:
            self.update_log()
        self.root.after(150, self.poll)


def capture_overlay(overlay, destination):
    from PIL import ImageGrab

    windows = (overlay.messages.winfo_toplevel(), overlay.start_button.winfo_toplevel(),
               overlay.stop_button.winfo_toplevel())
    left = min(window.winfo_rootx() for window in windows)
    top = min(window.winfo_rooty() for window in windows)
    right = max(window.winfo_rootx() + window.winfo_width() for window in windows)
    bottom = max(window.winfo_rooty() + window.winfo_height() for window in windows)
    try:
        for hwnd in overlay.handles:
            if not overlay.user.SetWindowDisplayAffinity(hwnd, 0):
                raise OSError("无法捕获日志浮窗")
        ctypes.windll.dwmapi.DwmFlush()
        ImageGrab.grab((left, top, right, bottom), all_screens=True).save(destination)
    finally:
        for hwnd in overlay.handles:
            overlay.user.SetWindowDisplayAffinity(hwnd, 0x11)


def main():
    parser = argparse.ArgumentParser(description="明日方舟半透明置顶日志窗")
    parser.add_argument("game", type=Path, nargs="?", default=asset_path("rebuild_example.json"))
    parser.add_argument("--capture-overlay", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    instance = kernel.CreateMutexW(None, False, r"Local\ArknightsRebuild.PythonOverlay")
    if not instance:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
            return
        overlay = Overlay(args.game)
        if args.capture_overlay:
            overlay.root.after(400, capture_overlay, overlay, args.capture_overlay)
        try:
            overlay.root.mainloop()
        except KeyboardInterrupt:
            overlay.interrupt()
    finally:
        kernel.CloseHandle(instance)


if __name__ == "__main__":
    main()
