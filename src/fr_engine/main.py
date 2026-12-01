from fr_engine.services.pipeline_builder import build_pipeline
from fr_engine.ml.model_resolver import build_detector, build_embedder
from fr_engine.index.image_source import LocalFolderSource
from fr_engine.index.store.npzstore import NpzStore
from fr_engine.services.drawer import draw_bbox
from fr_engine.index.manager import StoreIndexManager
from fr_engine.index.syncer import Syncer

import cv2

def main():
    source = LocalFolderSource("data/images")
    store = NpzStore("data/images/index.npz")    

    pipeline = build_pipeline("scrfd_500m", "mobilefacenet", source, store)

    cam = cv2.VideoCapture(0)  # Open the default camera
    while True:
        ret, frame = cam.read()
        if not ret:
            break

        # Process the frame through the recognition pipeline
        recognized_faces = pipeline.process(frame)

        # Draw bounding boxes and labels for each recognized face
        for face in recognized_faces:
            draw_bbox(frame, face)

        # Display the frame with drawn bounding boxes
        cv2.imshow("Face Recognition", frame)

        # Break the loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

if __name__ == "__main__":
    main()
