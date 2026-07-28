"""Per-trial stereo audio recorder driven by the PsychoPy experiment (BMC.py).

Records 16-bit, 44.1 kHz, 2-channel audio via PyAudio. Both participants'
wireless lapel microphones (DJI Mic Mini transmitters) feed one receiver that
presents them as the left and right channels of a single stereo input device —
so each trial produces one WAV with one participant per channel, which is what
the transcription pipeline's stereo-channel speaker assignment relies on.

Recording is started at trial onset (`start_recording_async`) and stopped at
trial end, when the WAV is written to:

    data_{condition}/{p1}_{p2}/audio_{p1}_{p2}_{routine}_{mic}_{YYYYMMDD}_{HHMMSS}.wav

Note the filename timestamp is taken when the file is SAVED, i.e. it marks the
end of the recording, not its start (trial start times come from the camera
filenames and the PsychoPy data files instead).
"""

import pyaudio
import wave
from typing import List, Optional, Callable
import os
from datetime import datetime
import threading
import time

class Microphone:
    def __init__(self, model: str = 'dji'):
        self.audio = pyaudio.PyAudio()
        self.stream = None
        self.frames = []
        self.is_recording = False
        self.mic_index = None
        self.condition = None
        # Default recording settings
        self.format = pyaudio.paInt16
        self.channels = 2
        self.rate = 44100
        self.chunk = 1024
        self.participant1_id = None
        self.participant2_id = None
        self.routine_number = None
        self.recording_thread = None
        self.recording_finished_callback: Optional[Callable[[str], None]] = None
        self.device_index = None
        model = model.lower()
        self.model = model
        if self.device_index is None:
            self.device_index = self.find_default_mic()

    @staticmethod
    def list_microphones() -> List[str]:
        """List all available microphone devices."""
        audio = pyaudio.PyAudio()
        mic_list = []
        
        for i in range(audio.get_device_count()):
            device_info = audio.get_device_info_by_index(i)
            if device_info['maxInputChannels'] > 0:  # Check if it's an input device
                # Print more detailed information
                print(f"ID {i}: {device_info['name']}")
                print(f"    Input channels: {device_info['maxInputChannels']}")
                print(f"    Sample rate: {device_info['defaultSampleRate']}")
                print(f"    Default channels: {device_info.get('defaultInputChannels', 'N/A')}")
                mic_list.append(f"ID {i}: {device_info['name']}")
        
        audio.terminate()
        return mic_list
    
    def set_participant_ids(self,participant1_id,participant2_id,mic_index,condition):
        self.participant1_id = participant1_id
        self.participant2_id = participant2_id
        self.mic_index = mic_index
        self.condition = condition

    def set_routine_info(self,routine_number):
        self.routine_number = routine_number

    def find_yeti_mic(self) -> Optional[int]:
        """Find the Blue Yeti microphone in the available devices.
        
        Returns:
            Optional[int]: Device index if found, None otherwise.
        """
        # List of possible names for the Yeti Classic microphone
        if self.mic_index == 1: 
            search_terms = ['3- yeti classic']  # Adjusted to search for '3- Yeti Classic'
        else:
            search_terms = ['2- yeti classic']  # Adjusted to search for '2- Yeti Classic'
        
        for i in range(self.audio.get_device_count()):
            device_info = self.audio.get_device_info_by_index(i)
            if device_info['maxInputChannels'] > 0:  # Verify it's an input device
                device_name = device_info['name'].lower()
                if any(term in device_name for term in search_terms):
                    print(f"Found Yeti microphone at index {i}")
                    self.device_index = i
                    return i
                    
        print(f"No Yeti {self.model} microphone found")
        return None

    def find_dji_mic(self):
        search_terms = 'dji mic mini'
        for i in range(self.audio.get_device_count()):
            device_info = self.audio.get_device_info_by_index(i)
            if device_info['maxInputChannels'] > 0:  # Verify it's an input device
                device_name = device_info['name'].lower()
                if search_terms in device_name:
                    print(f"found {search_terms} at index {i}")
                    self.device_index = i
                    return i
        print(f"No {search_terms} microphone found")
        return None
    
    def find_default_mic(self) -> Optional[int]:
        """Find the system default microphone.
        
        Returns:
            Optional[int]: Device index of the default microphone, None if not found
        """
        search_terms = 'dji mic mini'
        try:
            default_info = self.audio.get_default_input_device_info()
            default_index = default_info['index']
            print(f"Found default microphone: {default_info['name']} at index {default_index}")
            self.device_index = default_index
        except Exception as e:
            print(f"Could not find default microphone: {e}")
            return None
    
    def start_recording(self, device_index: Optional[int] = None) -> None:
        """Start recording from the specified or default microphone.
        
        Args:
            device_index (Optional[int]): Specific device index to use. If None, will attempt to find Yeti mic.
        
        Raises:
            RuntimeError: If recording is already in progress or if required parameters are missing
            ValueError: If device setup fails
        """
        if self.is_recording:
            raise RuntimeError("Recording is already in progress")
            
        if None in [self.participant1_id, self.participant2_id, self.routine_number]:
            raise RuntimeError("Participant IDs and routine number must be set before recording")
        
        if self.device_index is None:
            print("Warning: No specific microphone found, using system default")
            
        try:
            self.frames = []
            self.stream = self.audio.open(
                format=self.format,
                channels=self.channels,
                rate=self.rate,
                input=True,
                input_device_index=self.device_index,
                frames_per_buffer=self.chunk,
                stream_callback=self._callback
            )
            self.stream.start_stream()
            self.is_recording = True
            print(f"Recording started with device index: {self.device_index}")
            
        except Exception as e:
            self.is_recording = False
            raise ValueError(f"Failed to start recording: {str(e)}")

    def stop_recording(self) -> str:
        """Stop recording and save the audio to a WAV file.
        
        Returns:
            str: Path to the saved audio file
            
        Raises:
            RuntimeError: If no recording is in progress
        """
        if not self.is_recording:
            raise RuntimeError("No recording in progress")
        
        try:
            # Stop the stream first
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
            self.is_recording = False
            
            # Prepare output directory and filename
            output_dir = os.path.join('data_'+self.condition, f'{self.participant1_id}_{self.participant2_id}')
            os.makedirs(output_dir, exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f'audio_{self.participant1_id}_{self.participant2_id}_{self.routine_number}_{self.mic_index}_{timestamp}.wav'
            output_path = os.path.join(output_dir, filename)
            
            # Save the recorded data as a WAV file
            with wave.open(output_path, 'wb') as wf:
                wf.setnchannels(self.channels)
                wf.setsampwidth(self.audio.get_sample_size(self.format))
                wf.setframerate(self.rate)
                wf.writeframes(b''.join(self.frames))
                
            print(f"Recording saved to: {output_path}")
            return output_path
            
        except Exception as e:
            print(f"Error during recording cleanup: {str(e)}")
            raise

    def _callback(self, in_data, frame_count, time_info, status):
        """Callback function for audio stream."""
        self.frames.append(in_data)
        return (in_data, pyaudio.paContinue)

    def __del__(self):
        """Cleanup when the object is destroyed."""
        if self.stream is not None:
            self.stream.close()
        self.audio.terminate()

    def start_recording_async(self, device_index: Optional[int] = None, 
                            callback: Optional[Callable[[str], None]] = None) -> None:
        """Start recording asynchronously from the specified or default microphone.
        
        Args:
            device_index (Optional[int]): Specific device index to use
            callback (Optional[Callable[[str], None]]): Function to call when recording is finished
                                                      with the file path as argument
        """
        if self.is_recording:
            raise RuntimeError("Recording is already in progress")
        
        self.recording_finished_callback = callback
        self.recording_thread = threading.Thread(target=self._record_async)
        self.recording_thread.start()
        
    def _record_async(self):
        """Internal method to handle the recording process in a separate thread."""
        try:
            self.start_recording()
        except Exception as e:
            print(f"Error starting recording: {e}")
            return

    def stop_recording_async(self) -> None:
        """Stop the async recording process."""
        if not self.is_recording:
            raise RuntimeError("No recording in progress")
            
        try:
            file_path = self.stop_recording()
            if self.recording_finished_callback:
                self.recording_finished_callback(file_path)
        except Exception as e:
            print(f"Error stopping recording: {e}")
            
        if self.recording_thread:
            self.recording_thread.join()
            self.recording_thread = None

    def is_recording_active(self) -> bool:
        """Check if recording is currently active."""
        return self.is_recording


def on_recording_finished(file_path: str):
    print(f"Recording finished! File saved to: {file_path}")

if __name__ == "__main__":
    # Create and set up the microphone
    mic = Microphone()
    mic.set_participant_ids("P001", "P002",2)
    mic.set_routine_info("R1")
    mic.list_microphones()
    # # Start recording asynchronously
    # mic.start_recording_async(callback=on_recording_finished)

    # # Do other things while recording
    # print("Recording in progress...")
    # time.sleep(10)  # Simulate other work

    # # Stop recording when ready
    # mic.stop_recording_async()