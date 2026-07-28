"""Multi-camera video recorder driven by the PsychoPy experiment (BMC.py).

All six cameras are opened once, at session start, so that per-trial recording
only has to create `cv2.VideoWriter` objects — avoiding the multi-second delay
of reopening devices between trials. Recording is started and stopped per
trial: one writer thread per camera, released simultaneously via a shared
`threading.Event` so all cameras begin writing together.

Each per-trial output filename embeds a millisecond-precision start timestamp:

    cam{N}_{participant1}_{participant2}_{routine}_{YYYYMMDD}_{HHMMSS}_{ms}.avi

taken when that camera's writer is created, immediately before the synchronized
thread start. These per-camera timestamps are the basis for the audio / video /
gyroscope alignment described in the Data Descriptor (the cameras' start times
agree to within a few milliseconds; the clue-giver's cam01 is used as the
reference channel).
"""

import cv2
import time
import numpy as np
import threading
import os
from datetime import datetime

class CameraRecorder:
    def __init__(self):
        self.width = 1920   
        self.height = 1080
        self.cap = list(self.open_cameras())
        self.out = [None] * len(self.cap)
        self.participant1_id = None
        self.participant2_id = None
        self.routine_number = None
        self.cap_opened = False
        self.is_recording = False
        self.timestamp = None
        self.condition = None
        # Maps OS device order (VideoCapture index) to the physical camera
        # number used in filenames/labels, so "cam1".."cam4" are stable across
        # sessions regardless of USB enumeration order.
        self.correct_cam_index = [2,5,3,4,0,1]
        if self.cap is not None:
            self.cap_opened = True
        # Add FPS tracking for each camera
        self.fps_values = [0] * 6  # For 6 cameras
        self.frame_counts = [0] * 6
        self.start_times = [time.time()] * 6
        
        # Add threading-related attributes
        self.stop_flags = [threading.Event() for _ in range(6)]
        self.start_event = threading.Event()
        self.threads = []
        self.outs = [None] * 6
        self.frames = None

    def open_cameras(self):
        # Open the cameras and set the resolution
        cap1 = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        cap1.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap1.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap1.set(cv2.CAP_PROP_FPS, 30)
        print("Camera 1 opened")

        cap2 = cv2.VideoCapture(1, cv2.CAP_DSHOW)
        cap2.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap2.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap2.set(cv2.CAP_PROP_FPS, 30)
        print("Camera 2 opened")

        cap3 = cv2.VideoCapture(2, cv2.CAP_DSHOW)
        cap3.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap3.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap3.set(cv2.CAP_PROP_FPS, 30)
        print("Camera 3 opened")

        cap4 = cv2.VideoCapture(3, cv2.CAP_DSHOW)
        cap4.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap4.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap4.set(cv2.CAP_PROP_FPS, 30)
        print("Camera 4 opened")

        cap5 = cv2.VideoCapture(4, cv2.CAP_DSHOW)
        cap5.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap5.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap5.set(cv2.CAP_PROP_FPS, 30)
        print("Camera 5 opened")

        cap6 = cv2.VideoCapture(5, cv2.CAP_DSHOW)
        cap6.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap6.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap6.set(cv2.CAP_PROP_FPS, 30)
        print("Camera 6 opened")

        return cap1, cap2, cap3, cap4, cap5, cap6

    def set_routine_info(self,routine_number):
        self.routine_number = routine_number

    def clear_record_time(self):
        self.record_start_end_time = []

    def read_frames(self):
        ret1, frame1 = self.cap[0].read() # read frame camera one
        if not ret1:
            print("Can't receive frame from camera one. Exiting...")
            return [-1]
        ret2, frame2 = self.cap[1].read() # read frame camera two
        if not ret2:
            print("Can't receive frame from camera two. Exiting...")
            return [-1]
        ret3, frame3 = self.cap[2].read() # read frame camera three
        if not ret3:
            print("Can't receive frame from camera three. Exiting...")
            return [-1]
        ret4, frame4 = self.cap[3].read() # read frame camera four
        if not ret4:
            print("Can't receive frame from camera four. Exiting...")
            return [-1]
        ret5, frame5 = self.cap[4].read() # read frame camera five
        if not ret5:
            print("Can't receive frame from camera five. Exiting...")
            return [-1]
        ret6, frame6 = self.cap[5].read() # read frame camera six
        if not ret6:
            print("Can't receive frame from camera six. Exiting...")
            return [-1]
        return [frame1, frame2, frame3, frame4, frame5, frame6]

    def record_camera(self, cap, out, camera_index):
        # One instance of this runs per camera in its own thread; all threads
        # block on start_event so writing begins simultaneously across cameras.
        self.start_event.wait()
        start_time = time.perf_counter()
        print(f"Camera {camera_index} started at: {start_time:.6f}")
        frame_count = 0
        
        # Remove the frame timing logic and simplify the recording loop
        while not self.stop_flags[camera_index].is_set():
            ret, frame = cap.read()
            if not ret:
                print(f"Failed to read frame from camera {camera_index}")
                continue
            
            out.write(frame)
            frame_count += 1
            
            # Print FPS every 5 seconds
            current_time = time.perf_counter()
            if frame_count % 150 == 0:  # Check every 150 frames (approximately 5 seconds at 30 fps)
                elapsed = current_time - start_time
                current_fps = frame_count / elapsed
                print(f"Camera {self.correct_cam_index[camera_index]} current FPS: {current_fps:.2f}")

        end_time = time.perf_counter()
        actual_fps = frame_count / (end_time - start_time)
        print(f"Camera {self.correct_cam_index[camera_index]} stopped. Total frames: {frame_count}")
        print(f"Camera {self.correct_cam_index[camera_index]} average FPS: {actual_fps:.2f}")


    def start_recording(self,target_participant):
            frames = self.read_frames()
            if target_participant == "p1":
                target_participant_id = self.participant1_id + "_" + self.participant2_id
            elif target_participant == "p2":
                target_participant_id = self.participant2_id + "_" + self.participant1_id
            else:
                print("Invalid participant ID")
                return
            if not self.is_recording:
                if frames:
                    try:
                        
                        fourcc = cv2.VideoWriter_fourcc(*'XVID')
                        
                        # Create the directory if it doesn't exist
                        output_dir = f'data_{self.condition}/{self.participant1_id}_{self.participant2_id}'
                        os.makedirs(output_dir, exist_ok=True)
                        
                        # # Get actual camera FPS for the first camera
                        # actual_fps = self.cap[0].get(cv2.CAP_PROP_FPS)
                        # print(f"Actual FPS: {actual_fps}")
                        # if actual_fps <= 0:
                        #     actual_fps = 30.0  # Fallback to 30 if unable to get actual FPS
                        
                        # One VideoWriter per camera, each stamped with its own
                        # ms-precision creation time (wall-clock second from
                        # datetime.now(), millisecond field from the
                        # perf_counter tick). Writers are created sequentially
                        # here, immediately before the synchronized thread
                        # start, which is why per-camera start stamps differ by
                        # a few milliseconds.
                        for i, frame in enumerate(frames):
                            timestamp_ns = time.perf_counter_ns()
                            self.timestamp = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{timestamp_ns % 1_000_000_000 // 1_000_000:03d}"
                            filename = f'{output_dir}/cam{self.correct_cam_index[i]}_{target_participant_id}_{self.routine_number}_{self.timestamp}.avi'
                            self.out[i] = cv2.VideoWriter(filename, fourcc, 30, (self.width, self.height))
                        
                        # Reset stop flags and create new threads
                        for flag in self.stop_flags:
                            flag.clear()
                        self.threads = []
                        for i in range(len(self.cap)):
                            thread = threading.Thread(target=self.record_camera, args=(self.cap[i], self.out[i], i))
                            thread.start()
                            self.threads.append(thread)
                        
                        # Signal all threads to start recording simultaneously
                        self.start_event.set()
                        
                        self.is_recording = True
                        print(f"Recording started: output_cam[0-2]_{self.timestamp}.avi")
                    except Exception as e:
                        print(f"Error starting recording: {e}")
                else:
                    print("Failed to start recording: No frames captured")

    def set_participant_ids(self,participant1_id,participant2_id,condition="condition_single_no_board"):
        self.participant1_id = participant1_id
        self.participant2_id = participant2_id
        self.condition = condition

    def get_record_time(self):
        return self.record_start_end_time

    def stop_recording(self):
        if self.is_recording:
            try:
                # Signal all threads to stop
                for flag in self.stop_flags:
                    flag.set()
                
                # Wait for all threads to finish
                for thread in self.threads:
                    thread.join()

                # Note: self.outs is always a list of None (the writers live in
                # self.out), so this loop is a no-op as written; the writers are
                # actually finalized when self.out is reset below and the
                # objects are garbage-collected. Kept as-is to match the code
                # used during data collection.
                for out in self.outs:
                    if out is not None:
                        out.release()

                self.is_recording = False
                self.start_event.clear()
                self.threads = []
                self.out = [None] * len(self.cap)
                print(f"Recording stopped: output_cam[0-2]_{self.timestamp}.avi")
            except Exception as e:
                print(f"Error stopping recording: {e}")

    def display_active_cameras(self,frames):
        if not frames:
            print("No frames captured from any camera.")
            return

        # Calculate grid layout (2 rows x 3 columns for 6 cameras)
        window_width = 480
        window_height = 270
        margin = 30

        # Update FPS for each camera
        current_time = time.time()
        for i in range(len(frames)):
            self.frame_counts[i] += 1
            elapsed_time = current_time - self.start_times[i]
            
            if elapsed_time > 1:  # Update FPS every second
                self.fps_values[i] = self.frame_counts[i] / elapsed_time
                self.frame_counts[i] = 0
                self.start_times[i] = current_time

        for i, frame in enumerate(frames):
            # Add camera index and FPS to the frame
            
            cv2.putText(frame, f"Camera {self.correct_cam_index[i]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"FPS: {self.fps_values[i]:.1f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Create or get the window for this camera
            window_name = f'Camera {self.correct_cam_index[i]}'
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            
            # Calculate window position (2 rows x 3 columns)
            row = i // 3
            col = i % 3
            x_position = col * (window_width + margin)
            y_position = row * (window_height + margin)
            
            # Position and resize the window
            cv2.moveWindow(window_name, x_position, y_position)
            cv2.resizeWindow(window_name, window_width, window_height)
            
            cv2.imshow(window_name, frame)

    def release(self):
        self.cap[0].release()
        self.cap[1].release()
        self.cap[2].release()
        self.cap[3].release()
        self.cap[4].release()
        self.cap[5].release()

    def run(self):
        if not self.cap:
            print("No cameras were successfully opened. Exiting...")
            return

        print("Press 'R' to start/stop recording. Press 'Q' to quit.")
        
 
        # Create a dummy window for key handling
        cv2.namedWindow('Key Handler', cv2.WINDOW_NORMAL)
        cv2.moveWindow('Key Handler', 0, 0)
        cv2.resizeWindow('Key Handler', 300, 100)  # Resize to fit the text

        # Create a black image to display text
        instruction_image = np.zeros((100, 300, 3), dtype=np.uint8)

        # Add text instructions
        cv2.putText(instruction_image, "Press 'Q' to quit", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(instruction_image, "Press 'R' to record", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Display the instructions in the dummy window
        cv2.imshow('Key Handler', instruction_image)
        
        try:
            while True:
                frames = self.read_frames()
                self.display_active_cameras(frames)
                
                # Use the dummy window for key handling
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('r') or key == ord('R'):
                   
                    if not self.is_recording:
                        self.start_recording("p1")
                        print(f"'R' key pressed. Current recording state: {self.is_recording}")
                    else:
                        self.stop_recording()
                        print(f"'R' key pressed. Current recording state: {self.is_recording}")
                        
                
                elif key == ord('q') or key == ord('Q'):
                    print("'Q' key pressed. Exiting...")
                    self.stop_recording()
                    break

                # Add a small delay to reduce CPU usage
                time.sleep(0.01)

        finally:
            self.release()
            # Move cv2.destroyAllWindows() here
            cv2.destroyAllWindows()
            print("All resources released and windows closed.")


if __name__ == "__main__":
    recorder = CameraRecorder()
    recorder.set_participant_ids("vdieo_record_1","video_record_2","condition_single_no_board")
    recorder.run()
