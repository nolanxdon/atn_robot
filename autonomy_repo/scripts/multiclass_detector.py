#!/usr/bin/env python3

# Adapted from the Stanford Autonomous Systems Lab
# asl_tb3_driver/scripts/detector.py
# Modified to publish multiple object detection signals.

import time
import rclpy
import torch
import cv2

from rclpy.node import Node
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import Bool
from torchvision import transforms
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights,
)
from torchvision.utils import draw_bounding_boxes


class MulticlassDetector(Node):

    def __init__(self):
        super().__init__("multiclass_detector")

        self.declare_parameter("threshold", 0.5)
        self.declare_parameter("republish_img", True)

        weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        self.labels = weights.meta["categories"]

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = ssdlite320_mobilenet_v3_large(weights=weights)
        self.model = self.model.to(self.device)
        self.model.eval()

        self.preprocess = transforms.ToTensor()
        self.bridge = CvBridge()

        self.detection_publishers = {
            "stop sign": self.create_publisher(
                Bool, "/stop_sign_detected", 10
            ),
            "person": self.create_publisher(
                Bool, "/person_detected", 10
            ),
            "teddy bear": self.create_publisher(
                Bool, "/reindeer_detected", 10
            ),
        }

        self.highlight_pub = self.create_publisher(
            Image, "/multiclass_detector_image", 10
        )

        self.image_sub = self.create_subscription(
            Image, "/image", self.image_callback, 1
        )

        self.get_logger().info(
            f"Multiclass detector initialized on {self.device}"
        )

    def image_callback(self, img_msg):

        img_cv = self.bridge.imgmsg_to_cv2(img_msg, "rgb8")

        start_time = time.perf_counter()

        img_tensor = self.preprocess(img_cv).to(self.device)

        with torch.no_grad():
            output = self.model([img_tensor])[0]

        inference_time = time.perf_counter() - start_time

        threshold = self.get_parameter("threshold").value

        valid_mask = output["scores"] > threshold

        boxes = output["boxes"][valid_mask].cpu()
        scores = output["scores"][valid_mask].cpu()
        classes = output["labels"][valid_mask].cpu()

        detected_classes = {
            self.labels[int(label)] for label in classes
        }

        # Publish detection status for every target on every frame.
        for target, publisher in self.detection_publishers.items():
            msg = Bool()
            msg.data = target in detected_classes
            publisher.publish(msg)

        # Optional annotated camera image.
        if not self.get_parameter("republish_img").value:
            return

        colors = []
        viz_texts = []

        for label, score in zip(classes, scores):
            class_name = self.labels[int(label)]

            if class_name in self.detection_publishers:
                colors.append((0, 255, 0))
            else:
                colors.append((0, 0, 255))

            viz_texts.append(
                f"{class_name} [p={float(score):.3f}]"
            )

        img_viz = torch.from_numpy(
            img_cv.copy().transpose(2, 0, 1)
        )

        if len(boxes) > 0:
            img_viz = draw_bounding_boxes(
                img_viz, boxes, viz_texts, colors
            )

        img_viz = img_viz.numpy().transpose(1, 2, 0).copy()

        cv2.putText(
            img_viz,
            f"[{int(1000 * inference_time)} ms]",
            (25, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
        )

        self.highlight_pub.publish(
            self.bridge.cv2_to_imgmsg(img_viz, encoding="rgb8")
        )


def main():
    rclpy.init()
    node = MulticlassDetector()

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
