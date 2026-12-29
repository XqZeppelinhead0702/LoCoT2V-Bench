import os
import cv2
import numpy as np
from PIL import Image


def draw_label_cell(img_h, width, method_name, score_value=None, bg_color=(255, 255, 255)):
    img = np.full((img_h, width, 3), bg_color, dtype=np.uint8)

    font_name = cv2.FONT_HERSHEY_SIMPLEX

    scale_name = 1.3
    thick_name = 3

    color_name = (0, 0, 0)

    font_score = cv2.FONT_HERSHEY_SIMPLEX

    scale_score = 0.85
    thick_score = 2
    color_score = (60, 60, 60)

    gap = 20

    score_str = ""
    if score_value is not None:
        if isinstance(score_value, (float, int)):
            score_str = f"Score: {score_value:.2f}"
        else:
            score_str = str(score_value)

    (w_name, h_name), _ = cv2.getTextSize(method_name, font_name, scale_name, thick_name)

    total_h = h_name
    h_score = 0
    w_score = 0

    if score_str:
        (w_score, h_score), _ = cv2.getTextSize(score_str, font_score, scale_score, thick_score)
        total_h = h_name + gap + h_score

    center_y = img_h // 2
    text_top = center_y - (total_h // 2)

    y_name = text_top + h_name
    x_name = (width - w_name) // 2

    cv2.putText(
        img,
        method_name,
        (x_name, y_name),
        font_name,
        scale_name,
        color_name,
        thick_name,
        cv2.LINE_AA,
    )

    if score_str:
        y_score = y_name + gap + h_score
        x_score = (width - w_score) // 2
        cv2.putText(
            img,
            score_str,
            (x_score, y_score),
            font_score,
            scale_score,
            color_score,
            thick_score,
            cv2.LINE_AA,
        )

    return img


def get_relative_indices(total_frames, num_samples):
    indices = []
    for i in range(num_samples):
        pos = (i + 0.5) / num_samples
        idx = int(total_frames * pos)
        indices.append(min(idx, total_frames - 1))
    return indices


def generate_custom_score_grid(
    input_data, output_path, sample_id=None, num_samples=10, target_width=160, crop_square=True
):

    label_width = 340

    padding = 2
    bg_color = (255, 255, 255)

    title_height = 60

    title_font = cv2.FONT_HERSHEY_SIMPLEX

    title_scale = 1.2
    title_thick = 3

    rows = []
    first_video_timestamps = []

    for rank, item in enumerate(input_data):
        if len(item) == 3:
            name, path, score = item
        else:
            name, path = item
            score = None

        if not os.path.exists(path):
            raise FileNotFoundError(path)

        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        indices = []
        for i in range(num_samples):
            pos = (i + 0.5) / num_samples
            indices.append(min(int(total * pos), total - 1))

        if rank == 0:
            first_video_timestamps = [idx / fps for idx in indices]

        frames = []
        target_idx_ptr = 0
        current_frame_idx = 0
        num_targets = len(indices)

        while target_idx_ptr < num_targets:
            grabbed = cap.grab()
            if not grabbed:
                break

            if current_frame_idx == indices[target_idx_ptr]:
                ret, f = cap.retrieve()
                if ret:

                    h, w = f.shape[:2]
                    if crop_square:
                        min_d = min(h, w)
                        sx, sy = (w - min_d) // 2, (h - min_d) // 2
                        f = f[sy : sy + min_d, sx : sx + min_d]
                        f = cv2.resize(
                            f, (target_width, target_width), interpolation=cv2.INTER_AREA
                        )
                    else:
                        sc = target_width / w
                        f = cv2.resize(f, (target_width, int(h * sc)), interpolation=cv2.INTER_AREA)

                    frames.append(f)
                else:
                    frames.append(np.zeros((target_width, target_width, 3), np.uint8))

                target_idx_ptr += 1

            current_frame_idx += 1

        cap.release()

        while len(frames) < num_targets:
            frames.append(np.zeros((target_width, target_width, 3), np.uint8))

        im_h = frames[0].shape[0]
        spacer = np.full((im_h, padding, 3), bg_color, dtype=np.uint8)
        strip = frames[0]
        for f in frames[1:]:
            strip = np.hstack((strip, spacer, f))

        label_img = draw_label_cell(im_h, label_width, name, score, bg_color)
        full_row = np.hstack((label_img, spacer, strip))
        rows.append(full_row)

    if not rows:
        return

    final_spacer = np.full((padding, rows[0].shape[1], 3), bg_color, dtype=np.uint8)
    res = rows[0]
    for r in rows[1:]:
        res = np.vstack((res, final_spacer, r))

    if sample_id:
        final_w = res.shape[1]

        title_img = np.full((title_height, final_w, 3), bg_color, dtype=np.uint8)

        title_text = f"Sample ID: {sample_id}"

        (t_w, t_h), base = cv2.getTextSize(title_text, title_font, title_scale, title_thick)

        tx = label_width + padding

        ty = (title_height + t_h) // 2

        cv2.putText(
            title_img,
            title_text,
            (tx, ty),
            title_font,
            title_scale,
            (0, 0, 0),
            title_thick,
            cv2.LINE_AA,
        )

        res = np.vstack((title_img, res))

    if not cv2.imwrite(output_path, res):
        raise OSError(output_path)

    res_rgb = cv2.cvtColor(res, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(res_rgb)
    pdf_path = output_path.rsplit(".", 1)[0] + ".pdf"
    pil_img.save(pdf_path)
