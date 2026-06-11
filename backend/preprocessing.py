# -*- coding: utf-8 -*-
import cv2
import numpy as np
import base64
import logging
import math

logger = logging.getLogger("fish-length-detector")

def process_binarization(image_bytes: bytes, bbox: list = None, keypoints: list = None) -> dict:
    """
    BGR 이미지 바이트를 입력받아 이진화 누끼 처리를 수행한 뒤,
    컬러 누끼 이미지와 흑백 실루엣 마스크 이미지를 둘 다 Base64 데이터 URI로 반환합니다.
    (YOLO Bbox가 있을 경우 OpenCV GrabCut을 활용해 물고기 형상을 정확하게 누끼 따고, 없을 시 적응형 이진화로 폴백합니다.)
    """
    # 1. 이미지 디코딩
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("이미지를 디코딩할 수 없습니다.")
        
    h_orig, w_orig = img.shape[:2]
    
    # [성능/화질 최적화] GrabCut 속도 보장을 위해 가로 800px로 다운샘플링 연산
    target_width = 800
    scale = target_width / float(w_orig)
    target_height = int(h_orig * scale)
    img_resized = cv2.resize(img, (target_width, target_height), interpolation=cv2.INTER_AREA)
    
    mask = None
    # 2. YOLO Bbox 기반 정밀 GrabCut 누끼 수행 (최적의 어류 실루엣 추출)
    if bbox is not None and len(bbox) == 4:
        try:
            # Bbox 좌표 축소 스케일링
            bx, by, bw, bh = bbox
            bx_s = int(bx * scale)
            by_s = int(by * scale)
            bw_s = int(bw * scale)
            bh_s = int(bh * scale)
            
            # 경계선 예외 방어
            bx_s = max(0, min(bx_s, target_width - 1))
            by_s = max(0, min(by_s, target_height - 1))
            bw_s = max(1, min(bw_s, target_width - bx_s))
            bh_s = max(1, min(bh_s, target_height - by_s))
            
            rect = (bx_s, by_s, bw_s, bh_s)
            
            # GrabCut 마스크 및 버퍼 초기화
            gc_mask = np.zeros((target_height, target_width), np.uint8)
            bgdModel = np.zeros((1, 65), np.float64)
            fgdModel = np.zeros((1, 65), np.float64)
            
            # 3회 반복으로 고속 및 고화질 그래프컷 분리 완료
            cv2.grabCut(img_resized, gc_mask, rect, bgdModel, fgdModel, 3, cv2.GC_INIT_WITH_RECT)
            
            # foreground (1=GC_FGD, 3=GC_PR_FGD) 추출
            mask = np.where((gc_mask == 2) | (gc_mask == 0), 0, 255).astype('uint8')
            
            # 어류 내부 얼룩/줄무늬 구멍 메우기 및 모폴로지 스무딩
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            
            logger.info("🏁 [이진화 누끼 엔진] GrabCut 기반 정밀 어류 실루엣 추출 성공")
        except Exception as e:
            logger.warning(f"⚠️ GrabCut 기반 누끼 실패로 인해 적응형 이진화로 폴백합니다: {e}")
            mask = None
            
    # 3. 폴백: Bbox가 없거나 GrabCut 실패 시 기존의 적응형 이진화 연산 가동
    if mask is None:
        b_channel, _, _ = cv2.split(img_resized)
        blurred = cv2.GaussianBlur(b_channel, (5, 5), 0)
        binary = cv2.adaptiveThreshold(
            blurred, 255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 21, 2
        )
        
        # Bbox가 있을 경우 마스킹 적용
        if bbox is not None and len(bbox) == 4:
            bx, by, bw, bh = bbox
            bx_s = max(0, min(int(bx * scale), target_width - 1))
            by_s = max(0, min(int(by * scale), target_height - 1))
            bw_s = max(1, min(int(bw * scale), target_width - bx_s))
            bh_s = max(1, min(int(bh * scale), target_height - by_s))
            
            bbox_mask = np.zeros_like(binary)
            bbox_mask[by_s:by_s+bh_s, bx_s:bx_s+bw_s] = 255
            binary = cv2.bitwise_and(binary, bbox_mask)
            
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        morphed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=2)
        morphed = cv2.morphologyEx(morphed, cv2.MORPH_OPEN, kernel_close, iterations=1)
        
        contours, _ = cv2.findContours(morphed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        largest_contour = None
        max_area = 0
        for c in contours:
            area = cv2.contourArea(c)
            if area > max_area:
                max_area = area
                largest_contour = c
                
        mask = np.zeros_like(binary)
        if largest_contour is not None:
            cv2.drawContours(mask, [largest_contour], -1, 255, thickness=-1)
            
    # [Contour Hierarchy & Target Matching & Silhouette Recalibration]
    # To separate overlapping/touching fish, we apply morphological erosion first on the mask.
    # We use a 15x15 ellipse kernel for erosion.
    kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    eroded_mask = cv2.erode(mask, kernel_erode, iterations=1)
    
    # find contours using cv2.RETR_CCOMP or cv2.RETR_TREE
    contours_cc, hierarchy_cc = cv2.findContours(eroded_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    best_contour = None
    rx_orig, ry_orig, rw_orig, rh_orig = 0, 0, 0, 0

    if contours_cc:
        external_contours = []
        if hierarchy_cc is not None and len(hierarchy_cc) > 0:
            for idx, c in enumerate(contours_cc):
                if hierarchy_cc[0][idx][3] == -1:  # No parent -> external contour
                    external_contours.append((idx, c))
        else:
            external_contours = [(idx, c) for idx, c in enumerate(contours_cc)]

        if not external_contours:
            external_contours = [(idx, c) for idx, c in enumerate(contours_cc)]

        # Sort by contour area descending
        external_contours.sort(key=lambda x: cv2.contourArea(x[1]), reverse=True)
        top_contours = external_contours[:3]

        # Generate different masks for the top 3 contours
        masks = []
        for idx_c, c in top_contours:
            m = np.zeros_like(mask)
            cv2.drawContours(m, [c], -1, 255, -1)
            masks.append(m)

        # Determine target center in resized coords (800 width)
        target_center = None
        if keypoints is not None and len(keypoints) > 0:
            valid_kps = [kp for kp in keypoints if kp[0] > 0 and kp[1] > 0]
            if len(valid_kps) > 0:
                xs = [kp[0] for kp in valid_kps]
                ys = [kp[1] for kp in valid_kps]
                target_center = (sum(xs) / len(valid_kps) * scale, sum(ys) / len(valid_kps) * scale)
                logger.info(f"🎯 [Binarization] Matching contour using keypoints centroid: {target_center}")

        if target_center is None and bbox is not None and len(bbox) == 4:
            bx, by, bw, bh = bbox
            target_center = ((bx + bw / 2.0) * scale, (by + bh / 2.0) * scale)
            logger.info(f"🎯 [Binarization] Matching contour using bbox center: {target_center}")

        if target_center is None:
            # Fallback to image center
            target_center = (target_width / 2.0, target_height / 2.0)

        # Find closest contour among top_contours
        best_idx = -1
        min_dist = float('inf')
        for idx, (idx_c, c) in enumerate(top_contours):
            M = cv2.moments(c)
            if M["m00"] != 0:
                cX = M["m10"] / M["m00"]
                cY = M["m01"] / M["m00"]
            else:
                rx_c, ry_c, rw_c, rh_c = cv2.boundingRect(c)
                cX = rx_c + rw_c / 2.0
                cY = ry_c + rh_c / 2.0
            dist = math.sqrt((cX - target_center[0])**2 + (cY - target_center[1])**2)
            if dist < min_dist:
                min_dist = dist
                best_contour = c
                best_idx = idx

        if best_idx != -1:
            matched_eroded_mask = masks[best_idx]
            # Restore original scale of matched target fish via dilation
            dilated_matched_mask = cv2.dilate(matched_eroded_mask, kernel_erode, iterations=1)
            # Intersect with the original mask to maintain quality boundaries
            mask = cv2.bitwise_and(dilated_matched_mask, mask)
            
            # Recalculate original bounding rect after restoration
            restored_contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if restored_contours:
                best_restored = max(restored_contours, key=cv2.contourArea)
                rx, ry, rw, rh = cv2.boundingRect(best_restored)
                rx_orig = rx / scale
                ry_orig = ry / scale
                rw_orig = rw / scale
                rh_orig = rh / scale
                logger.info(f"🎯 [Binarization] Matched and restored target contour (Width: {rw_orig:.2f}px)")
            else:
                mask = np.zeros_like(mask)
        else:
            mask = np.zeros_like(mask)
    else:
        mask = np.zeros_like(mask)

    # 4. 실루엣 외곽선 팽창 (칼자름 방지)
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated_mask = cv2.dilate(mask, kernel_dilate, iterations=1)
    
    # 5. 컬러 누끼용 bitwise_and 알파 마스크 합성
    masked_color = cv2.bitwise_and(img_resized, img_resized, mask=dilated_mask)
    b_m, g_m, r_m = cv2.split(masked_color)
    rgba_color = cv2.merge((b_m, g_m, r_m, dilated_mask))
    
    # 6. PNG Base64 변환
    success_color, encoded_color = cv2.imencode(".png", rgba_color)
    success_silhouette, encoded_silhouette = cv2.imencode(".png", dilated_mask)
    if not (success_color and success_silhouette):
        raise ValueError("이미지를 PNG로 인코딩하는 데 실패했습니다.")
    
    base64_color = base64.b64encode(encoded_color).decode("utf-8")
    base64_silhouette = base64.b64encode(encoded_silhouette).decode("utf-8")
    
    # 7. 엣지 정밀 모드용 Canny Edge Detection 이미지 생성 (Canvas-A 전용)
    gray_for_edge = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    blurred_for_edge = cv2.GaussianBlur(gray_for_edge, (5, 5), 0)
    median_val = np.median(blurred_for_edge)
    lower_canny = int(max(0, 0.66 * median_val))
    upper_canny = int(min(255, 1.33 * median_val))
    edges = cv2.Canny(blurred_for_edge, lower_canny, upper_canny)
    kernel_edge = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    edges = cv2.dilate(edges, kernel_edge, iterations=1)
    # 엣지 정밀 모드용 스케치 (흰 배경에 검은 엣지)
    edge_sketch = cv2.bitwise_not(edges)
    success_edge, encoded_edge = cv2.imencode(".png", edge_sketch)
    base64_edge = base64.b64encode(encoded_edge).decode("utf-8") if success_edge else ""

    return {
        "binarized_image": f"data:image/png;base64,{base64_color}",
        "silhouette_image": f"data:image/png;base64,{base64_silhouette}",
        "edge_image": f"data:image/png;base64,{base64_edge}",
        "contour_bbox_orig": [rx_orig, ry_orig, rw_orig, rh_orig]
    }
