import cv2 as cv
from numpy import asarray

area_threshold = 5
debug = 1

# ← ÉLIMINER TOUT CE QUI EST À GAUCHE DE X=500
# Les parasites sont tous entre x=0 et x=300
# Le bouchon est toujours vers x=1315
X_PARASITE_MAX = 500   # tout ce qui est x < 500 → éliminé

masks_values = [
    [(105, 46,  132), (125, 239, 219)],
    [(110, 86,  132), (125, 239, 219)],
    [(111, 116, 132), (125, 239, 219)],
]

url = "http://10.10.45.99:8080/video"

cap = cv.VideoCapture(url)

if not cap.isOpened():
    print("Erreur ouverture flux video")
    exit()

while True:

    ret, image = cap.read()
    if not ret:
        print("Erreur lecture image")
        break

    image = asarray(image)
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    image_height, image_width, channels = image.shape

    if debug == 1:
        print("image width and height:", image_width, image_height)

    masks = []
    for mask_values in masks_values:
        mask = cv.inRange(hsv, mask_values[0], mask_values[1])
        masks.append(mask)

    final_mask = masks[0]
    for mask in masks[1:]:
        final_mask = cv.bitwise_or(final_mask, mask)

    if debug == 1:
        thresholded = cv.bitwise_and(image, image, mask=final_mask)
        cv.imshow('thr', thresholded)

    output = cv.connectedComponentsWithStats(final_mask, connectivity=8)
    num_labels = output[0]
    stats = output[2]

    effector_position = []

    for i in range(1, num_labels):

        area   = stats[i, cv.CC_STAT_AREA]
        width  = stats[i, cv.CC_STAT_WIDTH]
        height = stats[i, cv.CC_STAT_HEIGHT]

        if area > area_threshold and width >= 16 and height >= 16:

            centroid_x = (stats[i, cv.CC_STAT_LEFT]
                          + int(stats[i, cv.CC_STAT_WIDTH] / 2))
            centroid_y = (stats[i, cv.CC_STAT_TOP]
                          + int(stats[i, cv.CC_STAT_HEIGHT] / 2))

            if debug == 1:
                print(f"Zone {i} → x={centroid_x}  y={centroid_y}  aire={area}")

            # ← ÉLIMINER SEULEMENT CE QUI EST À GAUCHE
            if centroid_x > X_PARASITE_MAX:
                effector_position.append([area, centroid_x, centroid_y])
                if debug == 1:
                    print(f"    GARDÉ")
                    x = stats[i, cv.CC_STAT_LEFT]
                    y = stats[i, cv.CC_STAT_TOP]
                    w = stats[i, cv.CC_STAT_WIDTH]
                    h = stats[i, cv.CC_STAT_HEIGHT]
                    cv.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
            else:
                if debug == 1:
                    print(f"    ÉLIMINÉ parasite")

    effector_position = sorted(effector_position,
                               key=lambda x: x[0], reverse=True)

    if debug == 1:
        cv.imshow('Output', image)

    if len(effector_position) > 0:
        print("La position de l'effecteur :   x=", effector_position[0][1],
              "  y=", effector_position[0][2])
    else:
        print(" Rien détecté")

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()