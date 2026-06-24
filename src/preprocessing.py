

import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:

    if len(image.shape) == 2:

        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def remove_noise(gray_image: np.ndarray) -> np.ndarray:

    median = cv2.medianBlur(gray_image, 3)
    denoised = cv2.fastNlMeansDenoising(median, h=10)
    return denoised


def apply_threshold(gray_image: np.ndarray) -> np.ndarray:

    thresh = cv2.adaptiveThreshold(
        gray_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31,
        C=15,
    )
    return thresh


def deskew(image: np.ndarray) -> np.ndarray:

    gray = to_grayscale(image)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 10:

        return image

    angle = cv2.minAreaRect(coords)[-1]


    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        rotation_matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated


def enhance_image(gray_image: np.ndarray) -> np.ndarray:

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray_image)


def preprocess_pipeline_from_array(image: np.ndarray, save_debug: bool = False, debug_dir: str = "outputs") -> np.ndarray:

    deskewed = deskew(image)
    gray = to_grayscale(deskewed)
    enhanced = enhance_image(gray)
    denoised = remove_noise(enhanced)
    final = apply_threshold(denoised)

    if save_debug:
        import os
        os.makedirs(debug_dir, exist_ok=True)
        cv2.imwrite(f"{debug_dir}/debug_1_deskewed.png", deskewed)
        cv2.imwrite(f"{debug_dir}/debug_2_gray.png", gray)
        cv2.imwrite(f"{debug_dir}/debug_3_enhanced.png", enhanced)
        cv2.imwrite(f"{debug_dir}/debug_4_denoised.png", denoised)
        cv2.imwrite(f"{debug_dir}/debug_5_final.png", final)

    return final


def preprocess_pipeline(image_path: str, save_debug: bool = False, debug_dir: str = "outputs") -> np.ndarray:

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image at path: {image_path}")

    return preprocess_pipeline_from_array(image, save_debug=save_debug, debug_dir=debug_dir)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python preprocessing.py <image_path>")
        sys.exit(1)

    result = preprocess_pipeline(sys.argv[1], save_debug=True)
    print("Preprocessing complete. Debug images saved to outputs/")
