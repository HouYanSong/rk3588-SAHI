import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '.'))
import cv2
import numpy as np
from yolov8_utils import *
from sahi.slicing import get_slice_bboxes
from sahi.postprocess.utils import ObjectPrediction
from sahi.postprocess.combine import GreedyNMMPostprocess
from concurrent.futures import ThreadPoolExecutor
from rknnlite.api import RKNNLite


class YOLOv8_SAHI():
    def __init__(self, model_path, IMG_SIZE, OBJ_THRESH, NMS_THRESH, batch_size, overlap_ratio, silce, sahi_scale):
        self.model_path = model_path
        self.IMG_SIZE = IMG_SIZE
        self.OBJ_THRESH = OBJ_THRESH
        self.NMS_THRESH = NMS_THRESH
        self.batch_size = batch_size
        self.overlap_ratio = overlap_ratio
        self.slice = silce
        self.sahi_scale = sahi_scale

        self.rknn_lite_list = []
        print(self.batch_size)
        for i in range(self.batch_size):
            rknn_lite = RKNNLite()
            rknn_lite.load_rknn(self.model_path)
            rknn_lite.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)
            self.rknn_lite_list.append(rknn_lite)

        self.postprocess = GreedyNMMPostprocess(
            match_threshold=self.NMS_THRESH,
            match_metric="IOS",
            class_agnostic=True,
        )

    def getImageSlices(self, image, sahi_scale, overlap_ratio, slice):
        img_height, img_width = image.shape[:2]
        if slice:
            slice_height = sahi_scale[1]
            slice_width = sahi_scale[0]
        else:
            slice_height = img_height
            slice_width = img_width

        slice_bboxes = get_slice_bboxes(
            image_height = img_height,
            image_width = img_width,
            auto_slice_resolution = True,
            slice_height = slice_height,
            slice_width = slice_width,
            overlap_height_ratio = overlap_ratio,
            overlap_width_ratio = overlap_ratio,
        )
        img_batch = []
        for bbox in slice_bboxes:
            l, t, r, b = bbox
            img_batch.append(image[t:b, l:r])
        img_batch.append(image)
        slice_bboxes.append([0, 0, img_width, img_height])
        return img_batch, slice_bboxes

    def muti_thread_inference(self, image):
        img_batch, slice_bboxes = self.getImageSlices(image, self.sahi_scale, self.overlap_ratio, self.slice)
        with ThreadPoolExecutor(max_workers=self.batch_size) as executor:
            results = list(executor.map(infer_single_image, [(img, self.rknn_lite_list[i % self.batch_size], self.IMG_SIZE, self.OBJ_THRESH, self.NMS_THRESH) for i, img in enumerate(img_batch)]))
        return results, slice_bboxes
    
    def post_process(self, results, slice_bboxes):
        all_boxes = []
        for i, (boxes, classes, scores) in enumerate(results):
            if boxes is not None:
                boxes[:, 0] = boxes[:, 0] + slice_bboxes[i][0]
                boxes[:, 1] = boxes[:, 1] + slice_bboxes[i][1]
                boxes[:, 2] = boxes[:, 2] + slice_bboxes[i][0]
                boxes[:, 3] = boxes[:, 3] + slice_bboxes[i][1]
                boxes = boxes.astype(np.int32)
                for bbox, clsse, score in zip(boxes, classes, scores):
                    l, t, r, b = bbox
                    obj_item = ObjectPrediction(
                        bbox = [l, t, r, b],
                        score = float(score),
                        category_id = int(clsse)
                    )
                    all_boxes.append(obj_item)
        all_boxes_processed = self.postprocess(all_boxes)
        return all_boxes_processed

    def release(self):
        for rknn_lite in self.rknn_lite_list:
            rknn_lite.release()


if __name__ == '__main__':
    root_path = os.path.dirname(os.path.abspath(__file__))

    model_path = f"{root_path}/yolov8s.rknn"
    IMG_SIZE = [640, 640]
    OBJ_THRESH = 0.25
    NMS_THRESH = 0.45
    labels = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat", "traffic light",
              "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
              "elephant",
              "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis",
              "snowboard", "sports ball", "kite",
              "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife",
              "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza ", "donut",
              "cake", "chair", "sofa",
              "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote",
              "keyboard", "cell phone", "microwave",
              "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
              "hair drier", "toothbrush"]
    
    batch_size = 4
    overlap_ratio = 0.2
    
    slice = True
    sahi_scale = [640, 640]

    yolov8_sahi = YOLOv8_SAHI(model_path, IMG_SIZE, OBJ_THRESH, NMS_THRESH, batch_size, overlap_ratio, slice, sahi_scale)

    image = cv2.imread(f'{root_path}/test.jpg')
    results, slice_bboxes = yolov8_sahi.muti_thread_inference(image)

    all_boxes_processed = yolov8_sahi.post_process(results, slice_bboxes)
    yolov8_sahi.release()
    
    for box in all_boxes_processed:
        xmin, ymin, xmax, ymax = box.bbox.to_xyxy()
        score = box.score.value
        clsse = box.category.id
        cv2.rectangle(image, (xmin, ymin), (xmax, ymax), (255, 0, 0), 2)
        cv2.putText(image, '{0} {1:.2f}'.format(labels[clsse], score),
                    (xmin, ymin - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    
    cv2.imwrite(f"{root_path}/result.jpg", image)
