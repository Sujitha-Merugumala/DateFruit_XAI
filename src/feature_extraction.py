# import cv2
# import numpy as np
# import math
# from skimage.measure import shannon_entropy
# from skimage.feature import graycomatrix, graycoprops

# def extract_features(image):

#     # Read Image

#      # Image is already a NumPy array from Streamlit
#     if image is None:
#         return None

#     # Convert PIL RGB image to OpenCV BGR
#     image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)



#     # Grayscale
#     gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

#     # Blur
#     blur = cv2.GaussianBlur(gray, (5,5), 0)

#     # Threshold
#     _, thresh = cv2.threshold(
#         blur,
#         180,
#         255,
#         cv2.THRESH_BINARY_INV
#     )

#     # Morphological Operations
#     kernel = np.ones((5,5), np.uint8)

#     clean = cv2.morphologyEx(
#         thresh,
#         cv2.MORPH_OPEN,
#         kernel
#     )

#     clean = cv2.morphologyEx(
#         clean,
#         cv2.MORPH_CLOSE,
#         kernel
#     )

#     # Largest Contour
#     contours, _ = cv2.findContours(
#         clean,
#         cv2.RETR_EXTERNAL,
#         cv2.CHAIN_APPROX_SIMPLE
#     )

#     if len(contours) == 0:
#         return None

#     largest_contour = max(contours, key=cv2.contourArea)

#     # -----------------------
#     # Shape Features
#     # -----------------------

#     area = cv2.contourArea(largest_contour)

#     perimeter = cv2.arcLength(
#         largest_contour,
#         True
#     )

#     x, y, w, h = cv2.boundingRect(largest_contour)

#     aspect_ratio = w / h

#     hull = cv2.convexHull(largest_contour)

#     convex_area = cv2.contourArea(hull)

#     solidity = area / convex_area

#     equivalent_diameter = math.sqrt((4 * area) / math.pi)

#     circularity = (4 * math.pi * area) / (perimeter ** 2)

#     extent = area / (w * h)

#     major_axis = np.nan
#     minor_axis = np.nan
#     orientation = np.nan

#     if len(largest_contour) >= 5:
#         ellipse = cv2.fitEllipse(largest_contour)

#         (center), (axis1, axis2), angle = ellipse

#         major_axis = max(axis1, axis2)
#         minor_axis = min(axis1, axis2)
#         orientation = angle

#     # -----------------------
#     # Color Features
#     # -----------------------

#     mask = np.zeros(gray.shape, dtype=np.uint8)

#     cv2.drawContours(
#         mask,
#         [largest_contour],
#         -1,
#         255,
#         thickness=cv2.FILLED
#     )

#     # mean_blue, mean_green, mean_red, _ = cv2.mean(image, mask=mask)
#     std_blue = np.std(masked_pixels[:,0])
#     std_green = np.std(masked_pixels[:,1])
#     std_red = np.std(masked_pixels[:,2])
#     masked_pixels = image[mask == 255]

#     std_red = np.std(masked_pixels[:,0])
#     std_green = np.std(masked_pixels[:,1])
#     std_blue = np.std(masked_pixels[:,2])

#     # -----------------------
#     # Texture Features
#     # -----------------------

#     # entropy = shannon_entropy(gray)
#     gray_masked = cv2.bitwise_and(gray, gray, mask=mask)

#     entropy = shannon_entropy(gray_masked)

#     glcm = graycomatrix(
#         gray_masked,
#         distances=[1],
#         angles=[0],
#         levels=256,
#         symmetric=True,
#         normed=True
#     )

#     contrast = graycoprops(glcm, "contrast")[0,0]
#     energy = graycoprops(glcm, "energy")[0,0]
#     homogeneity = graycoprops(glcm, "homogeneity")[0,0]
#     correlation = graycoprops(glcm, "correlation")[0,0]

#     return {
#         "Area": area,
#         "Perimeter": perimeter,
#         "Width": w,
#         "Height": h,
#         "Aspect_Ratio": aspect_ratio,
#         "Convex_Area": convex_area,
#         "Solidity": solidity,
#         "Equivalent_Diameter": equivalent_diameter,
#         "Circularity": circularity,
#         "Extent": extent,
#         "Major_Axis": major_axis,
#         "Minor_Axis": minor_axis,
#         "Orientation": orientation,
#         "Mean_Red": mean_red,
#         "Mean_Green": mean_green,
#         "Mean_Blue": mean_blue,
#         "Std_Red": std_red,
#         "Std_Green": std_green,
#         "Std_Blue": std_blue,
#         "Entropy": entropy,
#         "Contrast": contrast,
#         "Energy": energy,
#         "Homogeneity": homogeneity,
#         "Correlation": correlation
#     }  











import cv2
import numpy as np
import math
from skimage.measure import shannon_entropy
from skimage.feature import graycomatrix, graycoprops


def extract_features(image):
    """
    Extract handcrafted features from a date fruit image.

    Parameters
    ----------
    image : numpy.ndarray
        RGB image obtained from:
            image = np.array(PIL.Image.open(...))

    Returns
    -------
    dict
        Dictionary containing extracted features.
        Returns None if no contour is found.
    """

    if image is None:
        return None

    # Convert RGB -> BGR (OpenCV format)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # ----------------------------
    # Preprocessing
    # ----------------------------

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh = cv2.threshold(
        blur,
        180,
        255,
        cv2.THRESH_BINARY_INV
    )

    kernel = np.ones((5, 5), np.uint8)

    clean = cv2.morphologyEx(
        thresh,
        cv2.MORPH_OPEN,
        kernel
    )

    clean = cv2.morphologyEx(
        clean,
        cv2.MORPH_CLOSE,
        kernel
    )

    # ----------------------------
    # Contours
    # ----------------------------

    contours, _ = cv2.findContours(
        clean,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return None

    largest_contour = max(contours, key=cv2.contourArea)

    # ----------------------------
    # Shape Features
    # ----------------------------

    area = cv2.contourArea(largest_contour)

    perimeter = cv2.arcLength(
        largest_contour,
        True
    )

    x, y, w, h = cv2.boundingRect(largest_contour)

    aspect_ratio = w / h

    hull = cv2.convexHull(largest_contour)

    convex_area = cv2.contourArea(hull)

    solidity = area / convex_area

    equivalent_diameter = math.sqrt((4 * area) / math.pi)

    circularity = (4 * math.pi * area) / (perimeter ** 2)

    extent = area / (w * h)

    major_axis = np.nan
    minor_axis = np.nan
    orientation = np.nan

    if len(largest_contour) >= 5:

        ellipse = cv2.fitEllipse(largest_contour)

        (_, _), (axis1, axis2), angle = ellipse

        major_axis = max(axis1, axis2)
        minor_axis = min(axis1, axis2)
        orientation = angle

    # ----------------------------
    # Color Features
    # ----------------------------

    mask = np.zeros(gray.shape, dtype=np.uint8)

    cv2.drawContours(
        mask,
        [largest_contour],
        -1,
        255,
        thickness=cv2.FILLED
    )

    mean_blue, mean_green, mean_red, _ = cv2.mean(
        image,
        mask=mask
    )

    masked_pixels = image[mask == 255]

    std_blue = np.std(masked_pixels[:, 0])
    std_green = np.std(masked_pixels[:, 1])
    std_red = np.std(masked_pixels[:, 2])

    # ----------------------------
    # Texture Features
    # ----------------------------

    gray_masked = cv2.bitwise_and(
        gray,
        gray,
        mask=mask
    )

    entropy = shannon_entropy(gray_masked)

    glcm = graycomatrix(
        gray_masked,
        distances=[1],
        angles=[0],
        levels=256,
        symmetric=True,
        normed=True
    )

    contrast = graycoprops(glcm, "contrast")[0, 0]
    energy = graycoprops(glcm, "energy")[0, 0]
    homogeneity = graycoprops(glcm, "homogeneity")[0, 0]
    correlation = graycoprops(glcm, "correlation")[0, 0]

    # ----------------------------
    # Return Features
    # ----------------------------

    return {

        "Area": area,
        "Perimeter": perimeter,
        "Width": w,
        "Height": h,
        "Aspect_Ratio": aspect_ratio,
        "Convex_Area": convex_area,
        "Solidity": solidity,
        "Equivalent_Diameter": equivalent_diameter,
        "Circularity": circularity,
        "Extent": extent,
        "Major_Axis": major_axis,
        "Minor_Axis": minor_axis,
        "Orientation": orientation,

        "Mean_Red": mean_red,
        "Mean_Green": mean_green,
        "Mean_Blue": mean_blue,

        "Std_Red": std_red,
        "Std_Green": std_green,
        "Std_Blue": std_blue,

        "Entropy": entropy,
        "Contrast": contrast,
        "Energy": energy,
        "Homogeneity": homogeneity,
        "Correlation": correlation

        
    }


