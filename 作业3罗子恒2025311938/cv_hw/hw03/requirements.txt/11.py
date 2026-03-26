import streamlit as st
import face_recognition
import cv2
import numpy as np
from PIL import Image
import os

# 配置页面
st.set_page_config(page_title="人脸识别工具", page_icon="👤", layout="wide")
st.title("人脸检测与识别工具")

# 加载人脸库（可选）
def load_face_database(db_path="face_database"):
    known_face_encodings = []
    known_face_names = []
    if not os.path.exists(db_path):
        os.makedirs(db_path)
        return known_face_encodings, known_face_names
    # 遍历人脸库文件
    for filename in os.listdir(db_path):
        if filename.endswith((".jpg", ".png", ".jpeg")):
            image_path = os.path.join(db_path, filename)
            face_image = face_recognition.load_image_file(image_path)
            face_encoding = face_recognition.face_encodings(face_image)
            if face_encoding:
                known_face_encodings.append(face_encoding[0])
                known_face_names.append(os.path.splitext(filename)[0])
    return known_face_encodings, known_face_names

# 人脸检测与识别函数
def process_face(image):
    # 转换为RGB（face_recognition要求）
    rgb_image = cv2.cvtColor(np.array(image), cv2.COLOR_BGR2RGB)
    # 检测人脸位置
    face_locations = face_recognition.face_locations(rgb_image)
    # 提取人脸特征编码
    face_encodings = face_recognition.face_encodings(rgb_image, face_locations)
    # 加载人脸库
    known_face_encodings, known_face_names = load_face_database()
    face_names = []
    for face_encoding in face_encodings:
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        name = "Unknown"
        # 取匹配度最高的人脸
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        if len(face_distances) > 0:
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = known_face_names[best_match_index]
        face_names.append(name)
    # 绘制人脸框和名称
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        cv2.rectangle(rgb_image, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(rgb_image, name, (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
    # 转换回BGR用于展示
    result_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    return result_image, len(face_locations)

# 上传图片或选择示例图
uploaded_file = st.file_uploader("上传图片（支持jpg/png/jpeg）", type=["jpg", "png", "jpeg"])
example_image = st.button("使用示例图测试")

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.subheader("原始图片")
    st.image(image, use_column_width=True)
    # 处理人脸
    result_img, face_count = process_face(image)
    st.subheader("检测结果")
    st.write(f"检测到{face_count}个人脸")
    st.image(result_img, use_column_width=True, channels="BGR")

if example_image:
    # 生成示例图（或替换为本地示例图路径）
    example_img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(example_img, "Example Face", (200, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    result_img, face_count = process_face(example_img)
    st.subheader("示例图检测结果")
    st.write(f"检测到{face_count}个人脸")
    st.image(result_img, use_column_width=True, channels="BGR")