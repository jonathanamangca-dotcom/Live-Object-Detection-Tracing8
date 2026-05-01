import streamlit as st
from streamlit_webrtc import webrtc_streamer
from streamlit_webrtc.models import VideoProcessorBase
from ultralytics import YOLO
import av
import cv2
import os

# Set page configuration
st.set_page_config(page_title="Live Object Detection & Tracing", layout="wide")

# Cache the model so it doesn't reload every rerun
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

st.title("🎥 Live Object Detection & Tracing")
st.write("Point your camera at objects to identify, count, and trigger alerts in real-time.")

# Sidebar configurations
st.sidebar.header("Configuration Settings")
target_object = st.sidebar.selectbox("Select object to track:", list(model.names.values()))
alert_threshold = st.sidebar.slider("Alert Threshold (Min instances):", 1, 10, 1)

# Session state initialization for thread-safe communication
if 'rtc_count' not in st.session_state:
    st.session_state.rtc_count = 0
if 'rtc_alert' not in st.session_state:
    st.session_state.rtc_alert = False
if 'save_frame' not in st.session_state:
    st.session_state.save_frame = False

class VideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.model = model

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")

        # Run YOLOv8 tracking
        results = self.model.track(
            img,
            persist=True,
            conf=0.5,
            verbose=False
        )

        annotated_frame = results[0].plot()

        # Object Counting
        count = 0
        if results[0].boxes is not None:
            for box in results[0].boxes:
                cls_id = int(box.cls)
                class_name = self.model.names[cls_id]
                if class_name == target_object:
                    count += 1
        
        # Determine Alert state
        is_alert = count >= alert_threshold

        # Safely store variables in session state from the background thread
        st.session_state["rtc_count"] = count
        st.session_state["rtc_alert"] = is_alert

        # Saving detected frames
        if st.session_state.get("save_frame", False):
            os.makedirs("saved_frames", exist_ok=True)
            cv2.imwrite("saved_frames/detected_frame.jpg", annotated_frame)
            st.session_state["save_frame"] = False  # Reset flag

        return av.VideoFrame.from_ndarray(annotated_frame, format="bgr24")

# Start WebRTC streamer
ctx = webrtc_streamer(
    key="object-detection",
    video_processor_factory=VideoProcessor,
    async_processing=True,  # smoother performance
    rtc_configuration={
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
    },
    media_stream_constraints={"video": True, "audio": False},
)

# Render live UI displays from state variables
st.write(f"### Object Count (Target: **{target_object}**): {st.session_state['rtc_count']}")

if st.session_state['rtc_alert']:
    st.warning(f"⚠️ ALERT: Threshold exceeded! Detected {st.session_state['rtc_count']} {target_object}(s).")

# Save frame button logic
if st.button("Save Current Frame"):
    st.session_state["save_frame"] = True
    st.success("Frame saved to 'saved_frames/detected_frame.jpg'")