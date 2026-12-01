import numpy as np
from fr_engine.services.recognition_pipeline import RecognizedFace
import cv2

def draw_bbox(frame: np.ndarray, information: RecognizedFace):
    """Draws a bounding box and label on the frame for the recognized face."""
    box = information.detection.box
    name = information.name
    score = information.match.score

    # Draw the bounding box
    cv2.rectangle(frame, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), 2)

    # Prepare the label with name and score
    label = f"{name} ({score:.2f})"
    
    # Calculate text size for background rectangle
    (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    
    # Draw background rectangle for text
    cv2.rectangle(frame, (int(box[0]), int(box[1] - text_height - baseline)), 
                  (int(box[0] + text_width), int(box[1])), (0, 255, 0), cv2.FILLED)
    
    # Put the label text above the bounding box
    cv2.putText(frame, label, (int(box[0]), int(box[1] - baseline)), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)