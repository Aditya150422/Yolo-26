import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2
import numpy as np


# st.set_page_config(page_title="YOLO-26 Dashboard", layout="wide")


# st.markdown("""
# <style>
# .main {
#     background: linear-gradient(135deg, #0f172a, #1e293b);
#     color: white;
# }
# h1 {
#     text-align: center;
# }
# .block-container {
#     padding-top: 2rem;
# }
# .card {
#     background-color: #1e293b;
#     padding: 15px;
#     border-radius: 12px;
#     text-align: center;
#     margin: 5px;
# }
# </style>
# """, unsafe_allow_html=True)


# model = YOLO("yolo26n.pt")


# st.markdown("<h1> YOLO-26 Smart Detection Dashboard</h1>", unsafe_allow_html=True)


# st.sidebar.header("⚙️ Controls")
# filter_obj = st.sidebar.text_input("Filter Object", "")
# confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.3)

# uploaded_file = st.file_uploader("📤 Upload an Image", type=["jpg", "png", "jpeg"])

# if uploaded_file:
#     image = Image.open(uploaded_file)

#     col1, col2 = st.columns(2)

#     # LEFT → ORIGINAL IMAGE
#     with col1:
#         st.subheader("🖼 Original Image")
#         st.image(image, use_container_width=True)

#     # RUN MODEL
#     results = model(image)

#     # RIGHT → DETECTION IMAGE
#     img = np.array(image)
#     img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

#     counts = {}

#     for box in results[0].boxes:
#         cls = int(box.cls[0])
#         conf = float(box.conf[0])
#         name = model.names[cls]

#         # FILTER + CONFIDENCE
#         if conf < confidence_threshold:
#             continue
#         if filter_obj and filter_obj.lower() not in name.lower():
#             continue

#         counts[name] = counts.get(name, 0) + 1

#         x1, y1, x2, y2 = map(int, box.xyxy[0])

#         cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

#         label = f"{name} {conf:.2f}"
#         cv2.putText(img, label, (x1, y1 - 10),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

#     img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

#     with col2:
#         st.subheader("🎯 Filtered Detection")
#         st.image(img, use_container_width=True)


    # st.subheader("📊 Object Summary")

    # if counts:
    #     cols = st.columns(len(counts))
    #     for i, (obj, count) in enumerate(counts.items()):
    #         cols[i].markdown(
    #             f"<div class='card'><h3>{obj}</h3><h2>{count}</h2></div>",
    #             unsafe_allow_html=True
    #         )
    # else:
    #     st.warning("No objects detected with current filter.")


    # st.subheader("🔍 Detection Details")

    # data = []
    # for box in results[0].boxes:
    #     cls = int(box.cls[0])
    #     conf = float(box.conf[0])
    #     name = model.names[cls]

    #     if conf < confidence_threshold:
    #         continue
    #     if filter_obj and filter_obj.lower() not in name.lower():
    #         continue

    #     data.append({
    #         "Object": name,
    #         "Confidence": round(conf, 2)
    #     })

    # st.dataframe(data, use_container_width=True)






st.set_page_config(page_title="YOLO-26 Live Detection", layout="wide")


model = YOLO("yolo26n.pt")


st.title("🎥 YOLO-26 Real-Time Object Detection")


st.sidebar.header("⚙️ Controls")
filter_obj = st.sidebar.text_input("Filter Object", "")
confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.3)

start = st.sidebar.button("▶ Start Camera")
stop = st.sidebar.button("⏹ Stop Camera")

frame_placeholder = st.empty()


if start:
    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to access camera")
            break

        
        results = model(frame)

        counts = {}

        for box in results[0].boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            name = model.names[cls]

            
            if conf < confidence_threshold:
                continue
            if filter_obj and filter_obj.lower() not in name.lower():
                continue

            counts[name] = counts.get(name, 0) + 1

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            label = f"{name} {conf:.2f}"
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        
        frame_placeholder.image(frame, channels="RGB", use_container_width=True)

        
        if stop:
            break

    cap.release()
    cv2.destroyAllWindows()