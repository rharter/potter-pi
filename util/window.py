
import os
import sys
import cv2

def has_gui_support():
    if sys.platform.startswith("linux"):
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            return False
        
    try:
        cv2.namedWindow("__test_gui__")
        cv2.destroyWindow("__test_gui__")
        return True
    except cv2.error:
        return False

class DummyWindow:
    def __init__(self, window_name: str = '', frame_counter: FrameCounter | None = None):
        pass

    def show(self, image: MatLike):
        pass

    @staticmethod
    def destroy_all_windows():
        pass

    @staticmethod
    def wait_key(delay: int = 1) -> int:
        return -1

class Window(DummyWindow):
    count = 0
    width = 736
    height = 544
    _gui_supported: bool | None = None

    @classmethod
    def _check_gui(cls) -> bool:
        if cls._gui_supported is None:
            cls._gui_supported = has_gui_support()
        return cls._gui_supported

    def __new__(
        cls,
        window_name: str,
        frame_counter: FrameCounter | None,
    ):
        if not cls._check_gui():
            return DummyWindow(window_name, frame_counter)

        return super().__new__(cls)

    def __init__(
        self, 
        window_name: str,
        frame_counter: FrameCounter | None,
    ):
        self.window_name = window_name
        self._frame_counter = frame_counter
        self._id = Window.count
        Window.count += 1

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, Window.width, Window.height)
        x_pos = round(self._id / (1728 / Window.width)) * Window.width
        y_pos = round(self._id % (1728 / Window.width)) * Window.height
        cv2.moveWindow(window_name, x_pos, y_pos)

    def show(self, image: MatLike):
        if self._frame_counter is not None:
            count = self._frame_counter.count()
            
            frame = image.copy()
            cv2.putText(
                frame,
                "{:.0f} fps".format(count),
                (10, 35),
                cv2.FONT_HERSHEY_PLAIN,
                1.0,
                (255, 255, 255),
            )
            cv2.imshow(self.window_name, frame)
        else:
            cv2.imshow(self.window_name, image)

    @staticmethod
    def destroy_all_windows():
        if Window._check_gui():
            cv2.destroyAllWindows()

    @staticmethod
    def wait_key(delay: int = 1) -> int:
        if not Window._check_gui():
            return -1
        return cv2.waitKey(delay)
