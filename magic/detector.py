"""
Keys
----
S - Save wand pattern as an image (for data collection)
Q - Quit
"""

import cv2 as cv
import numpy as np

import os
import sys
import time

from util.counter import FrameCounter

class DummyWindow:
    def __init__(self, window_name: str = '', frame_counter: FrameCounter | None = None):
        pass
    def show(self, image: MatLike):
        pass

class Window:
    count = 0
    width = 736
    height = 544

    def __init__(
        self, 
        window_name: str,
        frame_counter: FrameCounter | None,
    ):
        self.window_name = window_name
        self._frame_counter = frame_counter
        self._id = Window.count
        Window.count += 1

        cv.namedWindow(window_name, cv.WINDOW_NORMAL)
        cv.resizeWindow(window_name, Window.width, Window.height)
        x_pos = round(self._id / (1728 / Window.width)) * Window.width
        y_pos = round(self._id % (1728 / Window.width)) * Window.height
        cv.moveWindow(window_name, x_pos, y_pos)

    def show(self, image: MatLike):
        if self._frame_counter is not None:
            count = self._frame_counter.count()
            
            frame = image.copy()
            cv.putText(
                frame,
                "{:.0f} fps".format(count),
                (10, 35),
                cv.FONT_HERSHEY_PLAIN,
                1.0,
                (255, 255, 255),
            )
            cv.imshow(self.window_name, frame)
        else:
            cv.imshow(self.window_name, image)

class SpellDetector:
    """
    From the video stream, track the wand tip, determine what spell has been cast, and make magic!
    """

    def __init__(self, video_src, spell_classifier, spellcaster, debug_windows=False):
        self.video_src = video_src
        self.spell_classifier = spell_classifier
        self.spellcaster = spellcaster

        # Frame properties
        self.frame_index = 0
        self.prev_frame = None

        self.debug_windows = debug_windows
        if self.debug_windows:
            self.win_original = Window('Original', FrameCounter())
            self.win_background = Window('Background Removed', FrameCounter())
            self.win_points = Window('Points', FrameCounter())
            self.win_spell = Window('Spell', FrameCounter())
        else:
            self.win_original = DummyWindow()
            self.win_background = DummyWindow()
            self.win_points = DummyWindow()
            self.win_spell = DummyWindow()

        # Background subtraction properties
        self.background_subtractor = cv.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)

        # Detection & tracking properties
        self.update_interval = 2
        self.feature_params = dict(
            maxCorners = 5,
            qualityLevel = 0.01,
            minDistance = 30)
        self.lk_params = dict(
            winSize  = (40, 40),
            maxLevel = 7,
            criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 0.03))

        # Wand properties
        self.wand_tracks = []
        self.wand_pattern = None
        self.spell = ''
        self.max_frames_since_no_new_points = 30
        self.frames_since_no_new_points = 0

    def run(self, is_remove_background_enabled=False):
        """
        Run Spell Detector!
        """

        cap = cv.VideoCapture(self.video_src)
        self.frame_width = cap.get(cv.CAP_PROP_FRAME_WIDTH)
        self.frame_height = cap.get(cv.CAP_PROP_FRAME_HEIGHT)
        while(True):
            ret, frame = cap.read()
            if frame is None:
                break

            frame = cv.flip(frame, 1)
            frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

            if is_remove_background_enabled:
                frame_gray = self.remove_background(frame_gray, threshold_value=215)

            # Update points every x frames
            # if self.frame_index % self.update_interval == 0:
            self.points = self.find_points(frame_gray)

            self.track_wand(frame_gray)

            self.frame_index += 1
            self.prev_frame = frame_gray

            # Display original video stream
            if self.debug_windows:
                self.win_original.show(frame)

            # Press 'Q' to quit
            key = cv.waitKey(1)
            if key == ord('q'):
                break
            # Press 'S' to save wand pattern as an image
            elif key == ord('s'):
                if self.wand_pattern is not None:
                    self.save_wand_pattern(self.wand_pattern)

        cap.release()
        cv.destroyAllWindows()

    def remove_background(self, frame_gray, threshold_value=215):
        """
        Use background subtraction to improve wand tip detection.
        """
        frame = frame_gray.copy()
        # frame = cv.GaussianBlur(frame, (3, 3), 1)

        mask = self.background_subtractor.apply(frame_gray, learningRate=0.001)

        # remove the small noise specs
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
        frame_no_bg = cv.bitwise_and(frame, frame, mask=mask)

        _, frame_thresholded = cv.threshold(frame_no_bg, threshold_value, 255, cv.THRESH_BINARY)
        # frame_thresholded = cv.erode(frame_thresholded, None, iterations=1)
        # frame_thresholded = cv.dilate(frame_thresholded, None, iterations=2)

        self.win_background.show(frame_thresholded)

        return frame_thresholded

    def find_points(self, frame):
        """
        Find points to track... like the wand tip.
        """

        points = cv.goodFeaturesToTrack(frame, mask=None, **self.feature_params)

        vis = frame.copy()

        if points is not None:
            for p in points:
                x, y = p.astype(np.int32).ravel()
                cv.circle(vis, center=(x, y), radius=5, color=(255, 255, 255), thickness=-1)

        self.win_points.show(vis)

        return points

    def track_wand(self, frame):
        """
        Track the wand tip.
        """
        
        if self.prev_frame is None:
            return

        vis = np.zeros_like(frame)

        if self.points is None:
            if len(self.wand_tracks) > 0:
                self.frames_since_no_new_points += 1

                # Predict and cast spell when no new frames have been added after specified interval
                if self.frames_since_no_new_points > self.max_frames_since_no_new_points:
                    self.spell = self.predict_spell(self.wand_pattern)
                    if self.spell is not None:
                        self.spellcaster.cast_spell(self.spell)
                    
                    # Reset
                    self.wand_tracks.clear()
                    self.frames_since_no_new_points = 0
        else:
            # Calculate optical flow
            new_points, status, err = cv.calcOpticalFlowPyrLK(self.prev_frame, frame, self.points, None, **self.lk_params)

            # Select good points
            if new_points is not None:
                good_new = new_points[status==1]

                # Update points for optical flow calculation
                self.points = good_new.copy().reshape(-1, 1, 2)

                # Add points to tracks array
                for p in self.points:
                    x, y = p.astype(np.int32).ravel()
                    self.wand_tracks.append([x, y])

        if len(self.wand_tracks) > 0:
            x0, y0 = self.wand_tracks[0]
            for track in self.wand_tracks:
                x1, y1 = track
                cv.line(vis, (x0, y0), (x1, y1), (255, 255, 255), thickness=10)

                x0, y0 = track

            self.spell = ''
            self.grab_wand_pattern(vis)
        
        cv.putText(vis, f'spell: {self.spell}', (10,80), cv.FONT_HERSHEY_PLAIN, 4.0, (255,255,255), bottomLeftOrigin=False)
        
        self.win_spell.show(vis)

    def grab_wand_pattern(self, frame):
        """
        Grab the wand pattern.
        """

        contours, _ = cv.findContours(frame, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return

        # Assume wand pattern is the first contour...
        contour = contours[0]

        # Then, crop the pattern
        x, y, w, h = cv.boundingRect(contour)
        cropped_frame = frame[y-10:y+h+10, x-10:x+w+10]

        if np.sum(cropped_frame) > 0:
            cropped_frame = cv.resize(cropped_frame, (100, 100))
            self.wand_pattern = cropped_frame.copy()

            if self.debug_windows:
                cv.imshow('Wand Pattern', cropped_frame)

    def save_wand_pattern(self, frame, path='./data/'):
        """
        Save the wand pattern as an image. Used for data collection & model training.
        """

        filename = "pattern_" + str(time.time()) + ".png"
        cv.imwrite(os.path.join(path, filename), frame)


    def predict_spell(self, wand_pattern):
        """
        Predict the spell!
        """

        # Reshape wand pattern frame to be (n_batch=1, height, widgth, n_channels=1)
        wand_pattern = wand_pattern[np.newaxis, :, :, np.newaxis]
        # print(f"wand patter: {wand_pattern}")

        predicted_spell = self.spell_classifier.predict(wand_pattern)
        print(predicted_spell)
        
        return predicted_spell