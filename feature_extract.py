"""
FILE FEATURE_EXTRACT.PY - TRÍCH XUẤT ĐẶC TRƯNG TỪ VIDEO

ĐẦU VÀO (INPUT):
- Dataset video được tổ chức theo cấu trúc:
  - raw_videos/: Thư mục chứa các file video (.mp4, .avi, ...)
  - splits/: Các file text chứa danh sách video_id cho train.txt, val.txt, test.txt
  - config.py: File cấu hình chứa đường dẫn và tham số

ĐẦU RA (OUTPUT):
- features/visual/: Đặc trưng visual từ BLIP-2 cho train/val/test (.h5)
- features/motion/: Đặc trưng motion từ I3D cho train/val/test (.h5) 
- features/text/: Pseudo-captions từ BLIP-2 T5 cho train/val/test (.h5)
- features/relation/: Đặc trưng relation từ knowledge graph cho train/val/test (.h5)
- triplets/: File JSON chứa triplets trích xuất từ captions
- graph database: Neo4j chứa knowledge graph từ triplets

WORKFLOW TỔNG QUÁT:
1. Trích xuất pseudo-captions từ video frames bằng BLIP-2
2. Trích xuất triplets từ captions bằng Gemini AI
3. Xây dựng knowledge graph trong Neo4j
4. Trích xuất đặc trưng visual và motion từ video frames
5. Trích xuất đặc trưng relation từ knowledge graph embeddings
"""

# Import các thư viện cần thiết
import cv2          # Xử lý video và hình ảnh
import random       # Sampling ngẫu nhiên frames
import torch        # Deep learning framework
import os           # Xử lý file và đường dẫn
import h5py         # Lưu trữ dữ liệu dạng HDF5
import json         # Xử lý dữ liệu JSON
import re           # Regular expressions
import gc           # Garbage collection để giải phóng memory
import numpy as np  # Xử lý mảng số
from tqdm import tqdm  # Progress bar
from PIL import Image  # Xử lý hình ảnh
import torch.nn.functional as F  # Các hàm neural network
import time         # Để pause khi đạt rate limit

# Neo4j để lưu trữ knowledge graph
from neo4j import GraphDatabase
# Google Generative AI để trích xuất triplets
import google.generativeai as genai

# PyKEEN cho knowledge graph embeddings
from pykeen.datasets import PathDataset
from pykeen.pipeline import pipeline

# I3D model cho trích xuất motion features
from i3d.pytorch_i3d import InceptionI3d
# LAVIS BLIP-2 cho trích xuất visual features và captions
from lavis.models import load_model_and_preprocess

# File config chứa cấu hình dataset
from config import Config

# Khởi tạo random seed để đảm bảo reproducibility
random.seed(1910)
# Thiết lập device: sử dụng GPU nếu có, không thì dùng CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# CẤU HÌNH KẾT NỐI NEO4J DATABASE
# Neo4j được sử dụng để lưu trữ knowledge graph từ triplets
URI = "neo4j+s://1173f1d2.databases.neo4j.io"        # Địa chỉ Neo4j database
USERNAME = "neo4j"                 # Tên đăng nhập
PASSWORD = "vtKAbo2RTOIQdS2CK3KpymkFWlbr73Rvmv-Egbouge8"  # Mật khẩu
AUTH = (USERNAME, PASSWORD)        # Thông tin xác thực

# Tạo kết nối và verify
with GraphDatabase.driver(URI, auth=AUTH) as driver:
    driver.verify_connectivity()

# KHỞI TẠO MÔ HÌNH I3D CHO TRÍCH XUẤT MOTION FEATURES
# I3D là mô hình 3D ConvNet được pre-train để nhận diện hành động
i3d = InceptionI3d(400, in_channels=3)    # 400 classes, 3 RGB channels
i3d.replace_logits(157)                   # Thay đổi output layer cho 157 classes của Charades dataset
i3d.load_state_dict(torch.load('./i3d/models/rgb_charades.pt'))  # Load pre-trained weights
i3d.to(device)                            # Chuyển model lên GPU/CPU

def compute_rgb_stream(frames, frame_id, pos=None, T_w=16, device='cuda'):
    """
    TRÍCH XUẤT TEMPORAL WINDOW RGB FRAMES CHO I3D MODEL
    
    Extracts a temporal window of RGB frames centered at a given frame index, optionally cropping to a specified region,
    normalizes and arranges them into a tensor suitable for deep learning models.
    
    Args:
        frames (list or np.ndarray): List hoặc array chứa các frame video (H x W x C, uint8).
        frame_id (int): Index của frame trung tâm trong temporal window.
        pos (tuple, optional): (x1, y1, x2, y2) tọa độ để crop từng frame. Nếu None thì dùng toàn frame.
        T_w (int, optional): Kích thước temporal window (số frames trích xuất). Mặc định 16.
        device (str, optional): Device để chuyển output tensor ('cuda' hoặc 'cpu'). Mặc định 'cuda'.
    
    Returns:
        torch.Tensor: Tensor shape (1, C, T_w, 224, 224) chứa normalized RGB frames.
    """
    
    # Tính toán vị trí bắt đầu và kết thúc của temporal window
    half_T = (T_w - 1) // 2              # Một nửa kích thước window
    num_frames = len(frames)              # Tổng số frames trong video

    # Đảm bảo không vượt quá ranh giới video
    start_idx = max(0, frame_id - half_T)
    end_idx = min(num_frames - 1, frame_id + half_T)

    # Crop frames nếu có chỉ định vị trí, không thì lấy toàn frame
    if pos is not None:
        x1, y1, x2, y2 = map(int, pos)
        selected_frames = [frame[y1:y2, x1:x2] for frame in frames[start_idx:end_idx+1]]
    else:
        selected_frames = frames[start_idx:end_idx+1]

    # Chuyển đổi sang float32 và normalize về [0, 1]
    rgb_frames = np.array(selected_frames).astype(np.float32) / 255.0

    # Chuyển đổi từ (T, H, W, C) sang (C, T, H, W) để phù hợp với PyTorch
    rgb_frames = np.transpose(rgb_frames, (3, 0, 1, 2))

    # Chuyển sang tensor và thêm batch dimension
    rgb_tensor = torch.tensor(rgb_frames, dtype=torch.float32)

    # Resize tất cả frames về 224x224 (input size của I3D)
    rgb_tensor = F.interpolate(rgb_tensor, size=(224, 224), mode="bilinear", align_corners=False).unsqueeze(0)

    # Padding nếu số frames ít hơn T_w bằng cách repeat frame cuối
    if rgb_tensor.shape[2] < T_w:
        pad = rgb_tensor[:, :, -1:, :, :].repeat(1, 1, T_w - rgb_tensor.shape[2], 1, 1)
        rgb_tensor = torch.cat([rgb_tensor, pad], dim=2)

    return rgb_tensor.to(device)

def extract_frames(video_path):
    """
    TRÍCH XUẤT TẤT CẢ FRAMES TỪ FILE VIDEO
    
    Extracts all frames from a video file.
    
    Args:
        video_path (str): Đường dẫn đến file video input.
    
    Returns:
        list: List chứa các frames (numpy arrays) được trích xuất từ video.
    """

    # Mở video file bằng OpenCV
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    # Đọc từng frame cho đến hết video
    while cap.isOpened():
        ret, frame = cap.read()  # ret: boolean success, frame: array data
        if not ret:              # Nếu không đọc được frame nào nữa
            break
        frames.append(frame)     # Thêm frame vào list
    
    # Giải phóng video capture object
    cap.release()
    return frames

def sample_frames(video_path, num_samples = 30):
    """
    SAMPLING MỘT SỐ FRAMES CHỈ ĐỊNH TỪ VIDEO
    
    Samples a specified number of frames from a video.
    
    Args:
        video_path (str): Đường dẫn đến file video.
        num_samples (int, optional): Số frames để sample từ video. Mặc định 30.
    
    Returns:
        tuple:
            sampled_frames (list): List các sampled frames.
            frames (list): List tất cả frames được trích xuất từ video.
            frame_ids (list or None): List indices của sampled frames, hoặc None nếu tổng số frames <= num_samples.
    """

    # Trích xuất tất cả frames từ video
    frames = extract_frames(video_path)
    num_frames = len(frames)

    # Nếu video có ít frames hơn hoặc bằng số samples mong muốn
    if num_frames <= num_samples:
        return frames, frames, None

    # Random sampling num_samples frames và sắp xếp theo thứ tự thời gian
    frame_ids = sorted(random.sample(range(num_frames), num_samples))
    sampled_frames = [frames[i] for i in frame_ids]

    return sampled_frames, frames, frame_ids

def extract_vit_features(loader):
    """
    TRÍCH XUẤT VISUAL VÀ MOTION FEATURES TỪ VIDEO FRAMES
    
    Extracts visual and motion features from video frames using BLIP-2 and I3D model.
    
    Args:
        loader: Object cung cấp truy cập đến dataset paths, video types và feature storage locations.
            - loader.raw_path: Đường dẫn đến folder chứa raw video files.
            - loader.list_path: Format string cho đường dẫn đến split file (train/val/test).
            - loader.vid_type: Video file extension/type.
            - loader.feature_paths: Dictionary chứa format strings để lưu extracted features.
    
    Processes each split ("train", "val", "test") by:
        - Đọc video IDs từ split file.
        - Sampling frames từ mỗi video.
        - Trích xuất motion features sử dụng I3D model.
        - Trích xuất visual features sử dụng BLIP2-based Vision Transformer.
        - Lưu extracted features vào HDF5 files.
    
    Returns:
        None. Function lưu extracted features vào disk dưới định dạng HDF5 cho mỗi split.
    """

    # Load BLIP-2 model cho visual feature extraction
    v_model, v_vis_processors, _ = load_model_and_preprocess(name="blip2_feature_extractor", model_type="pretrain", is_eval=True, device=device)
    print("Extracting visual features...")
    data_folder_path = loader.raw_path
    
    # Xử lý từng split: train, validation, test
    for split in ["train", "val", "test"]:
        print(f"Processing {split} split...")
        
        # Đọc danh sách video IDs từ split file
        split_file = loader.list_path.format(split)
        with open(split_file, 'r') as f:
            video_ids = [line.strip() for line in f.readlines() if line.strip()]

        # Khởi tạo dictionaries để lưu features
        visual_features = {}    # BLIP-2 visual features
        motion_features = {}    # I3D motion features  
        text_features = {}      # Placeholder cho text features

        # Xử lý từng video
        for vid_id in tqdm(video_ids, desc=f"{split} processing"):
            # Tạo đường dẫn đầy đủ đến video file
            vid_path = os.path.join(data_folder_path, f'{vid_id}.{loader.vid_type}')
            
            # Sample frames từ video
            sampled_frames, frames, frame_ids = sample_frames(vid_path)
            
            # Khởi tạo lists để lưu features của video này
            visual_features[vid_id] = []
            motion_features[vid_id] = []
            text_features[vid_id] = []
            
            # Xử lý từng sampled frame
            for id, frame in enumerate(sampled_frames):
                # Xác định frame_id trong video gốc
                if frame_ids is not None:
                    frame_id = frame_ids[id]
                else:
                    frame_id = id
                
                # === TRÍCH XUẤT MOTION FEATURES BẰNG I3D ===
                # Tạo RGB tensor cho I3D (temporal window of 16 frames)
                rgb_tensor = compute_rgb_stream(frames, frame_id)
                # Extract motion features từ I3D model
                motion = i3d.extract_features(rgb_tensor).squeeze()
                motion_features[vid_id].append(motion.detach().cpu().numpy())

                # === TRÍCH XUẤT VISUAL FEATURES BẰNG BLIP-2 ===
                # Chuyển đổi color space từ BGR sang RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # Resize và tạo PIL Image cho BLIP-2
                blip2_image = Image.fromarray(cv2.resize(frame, (596, 437)))
                blip2_image = blip2_image.convert("RGB")

                # Preprocess image cho BLIP-2
                v_image = v_vis_processors["eval"](blip2_image).unsqueeze(0).to(device)
                # Extract visual features từ BLIP-2
                features_image = v_model.extract_features({"image": v_image}, mode="image")
                visual_features[vid_id].append(features_image.image_embeds_proj.mean(dim=1).detach().cpu().numpy())

            # Xử lý squeeze dimensions cho visual features nếu cần
            data = np.array(visual_features[vid_id])
            if len(data.shape) == 3:
                squeezed_data = np.squeeze(data, axis=1)
                visual_features[vid_id] = squeezed_data

            # Garbage collection để giải phóng memory
            gc.collect()
            torch.cuda.empty_cache()

        # === LUU VISUAL FEATURES VÀO HDF5 FILE ===
        visual_path = loader.feature_paths["visual"].format(split)    
        with h5py.File(visual_path, "w") as h5f:
            for key, value in visual_features.items():
                h5f.create_dataset(key, data=np.array(value, dtype=np.float32))

        # === LUU MOTION FEATURES VÀO HDF5 FILE ===
        motion_path = loader.feature_paths["motion"].format(split)
        with h5py.File(motion_path, "w") as h5f:
            for key, value in motion_features.items():
                h5f.create_dataset(key, data=np.array(value, dtype=np.float32))

    # Giải phóng models khỏi memory
    del v_model
    del v_vis_processors
    torch.cuda.empty_cache()
    gc.collect()

def extract_text(loader):
    """
    TRÍCH XUẤT PSEUDO-CAPTIONS (TEXT FEATURES) TỪ VIDEO FRAMES SỬ DỤNG BLIP-2
    
    Extracts pseudo-captions (text features) from video frames using BLIP-2.
    
    Args:
        loader: Object chứa dataset paths và configuration. Phải có các attributes sau:
            - raw_path: Đường dẫn đến folder chứa raw video files.
            - list_path: Format string cho đường dẫn đến split files (train/val/test).
            - vid_type: Video file extension (ví dụ: 'mp4').
            - feature_paths: Dictionary với keys cho các loại features (ví dụ: 'text') và format strings cho output paths.
    
    - Xử lý mỗi video trong train, val, và test splits.
    - Với mỗi video, sample frames và generate pseudo-captions sử dụng BLIP2-T5 model.
    - Lưu extracted text features cho mỗi video vào HDF5 file cho mỗi split.
    
    Returns:
        None. Function lưu extracted features vào disk.
    """

    # Load BLIP2-T5 model cho text generation (pseudo-captions)
    t_model, t_vis_processors, _ = load_model_and_preprocess(
        name="blip2_t5", model_type="pretrain_flant5xxl", is_eval=True, device=device
    )
    print("Extracting text...")
    data_folder_path = loader.raw_path
    
    # Xử lý từng split: train, validation, test
    for split in ["train", "val", "test"]:
        print(f"Processing {split} split...")
        
        # Đọc danh sách video IDs từ split file
        split_file = loader.list_path.format(split)
        with open(split_file, 'r') as f:
            video_ids = [line.strip() for line in f.readlines() if line.strip()]

        # Dictionary để lưu text features
        text_features = {}

        # Xử lý từng video
        for vid_id in tqdm(video_ids, desc=f"{split} processing"):
            # Tạo đường dẫn đầy đủ đến video file
            vid_path = os.path.join(data_folder_path, f'{vid_id}.{loader.vid_type}')
            
            # Sample frames từ video
            sampled_frames, frames, frame_ids = sample_frames(vid_path)
            
            # Khởi tạo list để lưu pseudo-captions của video này
            text_features[vid_id] = []
            
            # Generate pseudo-caption cho từng frame
            for id, frame in enumerate(sampled_frames):
                # Chuyển đổi color space từ BGR sang RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # Resize và tạo PIL Image cho BLIP-2
                blip2_image = Image.fromarray(cv2.resize(frame, (596, 437)))
                blip2_image = blip2_image.convert("RGB")

                # Preprocess image cho BLIP2-T5
                t_image = t_vis_processors["eval"](blip2_image).unsqueeze(0).to(device)
                # Generate pseudo-caption từ image
                pseudo_caption = t_model.generate({"image": t_image})
                text_features[vid_id].append(pseudo_caption)

            # Garbage collection để giải phóng memory
            gc.collect()
            torch.cuda.empty_cache()

        # === LUU TEXT FEATURES VÀO HDF5 FILE ===
        text_path = loader.feature_paths["text"].format(split)
        with h5py.File(text_path, "w") as h5f:
            for key, value in text_features.items():
                h5f.create_dataset(key, data=value)

    # Giải phóng models khỏi memory
    del t_model
    del t_vis_processors
    torch.cuda.empty_cache()
    gc.collect()

def read_caption(path, captions, caption_list):
    """
    ĐỌC CAPTIONS TỪ HDF5 FILE VÀ CẬP NHẬT DICTIONARIES VÀ LISTS
    
    Reads captions from an HDF5 file and updates the provided dictionaries and lists.
    
    Args:
        path (str): Đường dẫn file đến HDF5 file chứa caption data.
        captions (dict): Dictionary được cập nhật, trong đó mỗi key từ HDF5 file maps tới list các unique caption strings.
        caption_list (list): List được extend với tất cả unique caption strings tìm thấy trong HDF5 file.
    
    Returns:
        None: Function cập nhật `captions` dictionary và `caption_list` list in place.
    """

    # Đọc captions từ HDF5 file
    with h5py.File(path, "r") as f:
        for key in f.keys():                    # Duyệt qua tất cả video IDs
            data = f[key][:]                    # Đọc caption data cho video này
            # Decode bytes sang string nếu cần thiết
            data_str = [s.decode("utf-8") if isinstance(s, bytes) else s for s in data.flatten()]
            # Lưu unique captions cho video này
            captions[key] = list(set(data_str))
            # Thêm vào tổng list captions
            caption_list += list(set(data_str))

def extract_triplet(sentences, max_retries=3, api_counter=None):
    """
    TRÍCH XUẤT TỐI ĐA 30 RELATION TRIPLES TỪ SENTENCES SỬ DỤNG GEMINI AI
    
    Extracts up to 30 relation triples (subject, relation, object) from the provided sentences using a generative AI model.
    
    Args:
        sentences (str): Input sentences để trích xuất relation triples.
        max_retries (int, optional): Số lần thử tối đa để parse valid response từ model. Mặc định 3.
        api_counter (dict, optional): Dictionary để tracking số lần gọi API. Phải có key 'count'.
    
    Returns:
        list: List các tuples, mỗi cái đại diện cho relation triple với format (subject, relation, object).
              Trả về empty list nếu extraction thất bại sau số lần thử đã chỉ định.
    """
    
    # Cấu hình Google Gemini AI
    genai.configure(api_key="AIzaSyCSY9ihNWfnbVlHQh5EKIOX20dBduBn1ME")
    # genai.configure(api_key="AQ.Ab8RN6JIPm4pbJmTvB9VY8qHEy6B-ybVnaGVNr6m-pgJ0exH0A")
    model = genai.GenerativeModel("gemini-2.0-flash")
    
    # Tạo prompt để trích xuất triplets
    prompt = f"""
        Extract at most 30 relation triples (subject, relation, object) from the following sentences:

        "{sentences}"

        Return only a Python list of tuples in this format:
        [(subject1, relation1, object1), (subject2, relation2, object2), ...]
        Ensure the response is a valid Python list and nothing else.
        """
    
    # Thử tối đa max_retries lần
    for _ in range(max_retries):
        # Gọi Gemini AI để generate response
        response = model.generate_content(prompt)
        
        # Tăng counter nếu được cung cấp
        if api_counter is not None:
            api_counter['count'] += 1
        
        # Làm sạch response text
        clean_response = response.text.strip().replace("```python", "").replace("```", "").strip()
        
        try:
            # Parse response thành Python object
            triples = eval(clean_response)
            # Validate format: phải là list của tuples có 3 elements
            if isinstance(triples, list) and all(isinstance(t, tuple) and len(t) == 3 for t in triples):
                return triples
        except Exception:
            # Nếu parsing thất bại, thử lần tiếp theo
            continue
    
    # Trả về empty list nếu tất cả attempts đều thất bại
    return []

def insert_triples(triple):
    """
    CHÈN TRIPLE (SUBJECT, RELATION, OBJECT) VÀO NEO4J GRAPH DATABASE
    
    Inserts a triple (subject, relation, object) into a Neo4j graph database.
    
    Args:
        triple (tuple): Tuple chứa ba elements (subject, relation, object).
            - subject (str): Tên của subject entity.
            - relation (str): Loại relation giữa subject và object.
            - object (str): Tên của object entity.
    
    Result:
        None. Function thực hiện database operation để merge entities và relationship vào graph.
    """

    # Tạo session kết nối với Neo4j database
    with driver.session() as session:
        subj, rel, obj = triple
        
        # Cypher query để tạo entities và relationship
        # MERGE đảm bảo không tạo duplicate nodes/relationships
        query = """
        MERGE (a:Entity {name: $subj})      
        MERGE (b:Entity {name: $obj})       
        MERGE (a)-[:RELATION {type: $rel}]->(b)
        """
        # Thực thi query với parameters
        session.run(query, subj=subj, rel=rel.upper(), obj=obj)

def normalize_relation(relation):
    """
    CHUẨN HÓA RELATION STRING
    
    Normalizes a relation string by converting it to lowercase, replacing underscores with spaces,
    and inserting spaces between lowercase and uppercase letter transitions.
    
    Args:
        relation (str): Input relation string để normalize.
    
    Returns:
        str: Normalized relation string.
    """
    
    # Chuyển về lowercase
    relation = relation.lower()
    # Thay thế underscore bằng space
    relation = re.sub(r'_', ' ', relation)
    # Chèn space giữa lowercase và uppercase letters (camelCase -> camel Case)
    relation = re.sub(r'([a-z])([A-Z])', r'\1 \2', relation)
    return relation.strip()

def save_triplets(file_name, data):
    """LƯU TRIPLETS VÀO FILE TEXT FORMAT"""
    with open(file_name, "w") as f:
        for h, r, t in data:
            f.write(f"{h}\t{r}\t{t}\n")    # Tab-separated format

def read_video_list(txt_file):
    """ĐỌC DANH SÁCH VIDEO TỪ TEXT FILE"""
    with open(txt_file, "r") as f:
        return set(line.strip() for line in f.readlines())
    
def save_to_h5(filename, video_list, relation_features):
    """LƯU RELATION FEATURES VÀO HDF5 FILE"""
    with h5py.File(filename, "w") as hf:
        for video_id in video_list:
            if video_id in relation_features:   
                hf.create_dataset(video_id, data=relation_features[video_id])

def extract_triplets(loader, api_limit=1980, pause_duration=60):
    """
    TRÍCH XUẤT TRIPLETS TỪ CAPTIONS VÀ LƯU VÀO NEO4J DATABASE VỚI RATE LIMITING
    
    Extracts triplets from captions loaded via the provided loader object.
    
    Args:
        loader: Object cung cấp truy cập đến caption file paths và output triplet file path.
            - loader.feature_paths["text"]: Dictionary mapping split names ("train", "val", "test") tới caption file paths.
            - loader.triplet_path: Đường dẫn để lưu extracted triplets.
        api_limit (int, optional): Số lần gọi API tối đa trước khi pause. Mặc định 1500.
        pause_duration (int, optional): Thời gian pause (giây) khi đạt api_limit. Mặc định 60 giây (1 phút).
    
    Process:
        - Đọc captions từ train, val, và test splits.
        - Với mỗi caption, trích xuất triplets sử dụng `extract_triplet`.
        - Pause 1 phút sau mỗi 1500 API calls để tránh rate limit.
        - Filter và deduplicate valid triplets (tuples có length 3 với không có None values).
        - Insert mỗi valid triplet sử dụng `insert_triples`.
        - Lưu tất cả extracted triplets vào JSON file tại `triplet_path`.
    
    Returns:
        None. Function ghi extracted triplets vào file được chỉ định bởi loader.triplet_path.
    """

    print("Extracting triplets...")
    captions = {}              # Dictionary để lưu captions theo video ID
    caption_list = []          # List tất cả captions
    triplet_path = loader.triplet_path
    
    # === ĐỌC CAPTIONS TỪ TẤT CẢ SPLITS ===
    for split in ["train", "val", "test"]:
        caption_path = loader.feature_paths["text"].format(split)
        read_caption(caption_path, captions, caption_list)

    # === KHỞI TẠO API COUNTER ===
    api_counter = {'count': 0}
    total_videos = len(captions)
    print(f"Tổng số videos cần xử lý: {total_videos}")
    print(f"API limit: {api_limit} calls, pause: {pause_duration}s\n")

    # === TRÍCH XUẤT TRIPLETS CHO MỖI VIDEO ===
    triplets = {}
    processed = 0
    
    for key, value in tqdm(captions.items(), desc="Extracting triplets"):
        print(f"Extracting triplets for video {key}...")
        print(f"Captions: {value}")

        # key: video_id, value: list captions
        # Kiểm tra rate limit TRƯỚC khi gọi API
        if api_counter['count'] >= api_limit:
            print(f"\nĐã đạt {api_counter['count']} API calls. Tạm dừng {pause_duration} giây...")
            print(f"Đã xử lý: {processed}/{total_videos} videos")
            time.sleep(pause_duration)
            api_counter['count'] = 0  # Reset counter
            print("Tiếp tục xử lý...\n")
        
        # Trích xuất triplets từ captions của video này
        triplet = extract_triplet(value, api_counter=api_counter)
        processed += 1
        
        if triplet:
            # Filter valid triples: không None và có đủ 3 elements
            valid_triples = [t for t in triplet if t and all(x is not None for x in t) and len(t) == 3]
            # Deduplicate bằng set
            triplets[key] = list(set(valid_triples))
            
            # Insert từng triple vào Neo4j database
            for t in triplets[key]:
                insert_triples(t)
        else:
            triplets[key] = []
    
    # === LƯU TRIPLETS VÀO JSON FILE ===            
    with open(triplet_path, "w", encoding="utf-8") as f:
        json.dump(triplets, f)
    
    print(f"\nHoàn thành! Tổng API calls: {api_counter['count']}")
    print(f"Đã xử lý: {processed}/{total_videos} videos")

def graph_emb(dataset, model_name="ComplEx", emb_dim=100, num_epochs=100, batch_size=128):
    """
    TẠO KNOWLEDGE GRAPH EMBEDDINGS SỬ DỤNG PYKEEN
    
    Args:
        dataset: PyKEEN dataset object chứa triplets
        model_name: Tên model embedding (mặc định "ComplEx")
        emb_dim: Dimension của embeddings (mặc định 100)
        num_epochs: Số epochs training (mặc định 100)
        batch_size: Batch size cho training (mặc định 128)
    
    Returns:
        tuple: (result, entity_embeddings, relation_embeddings)
    """
    
    # Training knowledge graph embeddings sử dụng PyKEEN pipeline
    result = pipeline(
        dataset=dataset,
        model=model_name,
        model_kwargs=dict(embedding_dim=emb_dim),           # Cấu hình model parameters
        training_kwargs=dict(num_epochs=num_epochs, batch_size=batch_size),  # Training parameters
        device='cuda'                                        # Sử dụng GPU
    )
    # Lưu trained model
    result.save_to_directory("complex_model")

    # Lấy learned embeddings
    model = result.model
    e_emb = model.entity_representations[0]      # Entity embeddings
    r_emb = model.relation_representations[0]    # Relation embeddings
    return result, e_emb, r_emb

def extract_rel_features(loader):
    """
    TRÍCH XUẤT RELATION FEATURES TỪ KNOWLEDGE GRAPH VÀ LƯU CHO TRAINING/VALIDATION/TESTING
    
    Extracts relation features from a knowledge graph and saves them for training, validation, and testing.
    
    Args:
        loader: Object chứa paths và utilities cho loading/saving triplets, video lists, và features.
    
    Returns:
        None. Function lưu processed relation features vào disk cho mỗi data split ("train", "val", "test").
    """

    print("Extracting relation features...")
    
    # === TRUY VẤN TẤT CẢ TRIPLETS TỪ NEO4J DATABASE ===
    triplets = []
    query = """
    MATCH (h)-[r]->(t)
    RETURN h.name AS head, r.type AS relation, t.name AS tail
    """
    
    # Lấy tất cả triplets từ database
    with driver.session() as session:
        result = session.run(query)
        for record in result:
            # Validate data types và normalize
            if isinstance(record["head"], str) and isinstance(record["tail"], str) and isinstance(record["relation"], str):
                triplets.append((record["head"].lower(), normalize_relation(record["relation"]), record["tail"].lower()))

    # === CHIA TRIPLETS THÀNH TRAIN/VAL/TEST SPLITS ===
    random.shuffle(triplets)                           # Random shuffle để đảm bảo phân bố đều
    train_size = int(0.8 * len(triplets))             # 80% cho training
    valid_size = int(0.1 * len(triplets))             # 10% cho validation
    
    dt = {
        'train': triplets[:train_size],
        'val': triplets[train_size:train_size + valid_size],
        'test': triplets[train_size + valid_size:]      # 10% còn lại cho testing
    }

    # === LƯU SPLIT TRIPLETS VÀO FILES ===
    for split in ["train", "val", "test"]:
        split_path = loader.split_triplet_path.format(split)
        save_triplets(split_path, dt[split])

    # === TẠO PYKEEN DATASET VÀ TRAINING KNOWLEDGE GRAPH EMBEDDINGS ===
    dataset = PathDataset(
        training_path=loader.split_triplet_path.format('train'),
        validation_path=loader.split_triplet_path.format('val'),
        testing_path=loader.split_triplet_path.format('test')
    )

    # Training knowledge graph embeddings
    result, e_emb, r_emb = graph_emb(dataset)

    # === ĐỌC VIDEO TRIPLETS VÀ TẠO RELATION FEATURES ===
    # Đọc triplets đã trích xuất cho từng video
    with open(loader.triplet_path, "r", encoding="utf-8") as f:
        vid_triplets = json.load(f)

    # Deduplicate triplets cho mỗi video
    vid_triplets = {
        video_id: list({tuple(triplet) for triplet in triplets if len(triplet) == 3})
        for video_id, triplets in vid_triplets.items()
    }

    # === TRÍCH XUẤT RELATION FEATURES CHO MỖI VIDEO ===
    relation_features = {}
    for key, value in vid_triplets.items():           # key: video_id, value: list of triplets
        relation_features[key] = []
        
        # Xử lý từng triplet của video này
        for tri in value:
            e1, r, e2 = tri
            
            # Check xem entities và relations có trong trained embeddings không
            if e1 in result.training.entity_to_id and e2 in result.training.entity_to_id and r in result.training.relation_to_id:
                # Lấy IDs của entities và relation
                e1_id = result.training.entity_to_id[e1]
                e2_id = result.training.entity_to_id[e2]
                r_id = result.training.relation_to_id[r]

                # Trích xuất embeddings
                e1_embed = e_emb(indices=torch.tensor([e1_id])).detach().cpu().numpy().squeeze(0)
                e2_embed = e_emb(indices=torch.tensor([e2_id])).detach().cpu().numpy().squeeze(0)
                r_embed = r_emb(indices=torch.tensor([r_id])).detach().cpu().numpy().squeeze(0)

                # Concatenate embeddings để tạo relation feature vector
                relation_feat = np.concatenate([e1_embed, r_embed, e2_embed], axis=0)
                relation_features[key].append(relation_feat)

        # Chuyển thành numpy array
        relation_features[key] = np.array(relation_features[key])

    # === LƯU RELATION FEATURES CHO MỖI SPLIT ===
    for split in ["train", "val", "test"]:
        # Đọc danh sách videos cho split này
        vid_list = read_video_list(loader.list_path.format(split))
        # Lưu relation features cho các videos trong split này
        save_to_h5(loader.feature_paths["relation"].format(split), vid_list, relation_features)

def data_encoder(loader):
    """
    MAIN FUNCTION ĐỂ TRÍCH XUẤT TẤT CẢ CÁC LOẠI FEATURES
    
    Thực hiện toàn bộ pipeline trích xuất đặc trưng theo thứ tự:
    1. Trích xuất pseudo-captions từ video frames
    2. Trích xuất triplets từ captions và xây dựng knowledge graph
    3. Trích xuất visual và motion features từ video frames
    4. Trích xuất relation features từ knowledge graph
    
    Args:
        loader: Object chứa cấu hình dataset và đường dẫn
    """
    
    # Bước 1: Trích xuất text features (pseudo-captions)
    extract_text(loader)
    
    # Bước 2: Trích xuất triplets từ captions và tạo knowledge graph
    extract_triplets(loader)
    
    # Bước 3: Trích xuất visual và motion features
    extract_vit_features(loader)
    
    # Bước 4: Trích xuất relation features từ knowledge graph
    # (Chú ý: Dòng này bị comment trong code gốc)
    # extract_rel_features(loader)

if __name__ == "__main__":
    """
    MAIN EXECUTION BLOCK
    
    Khởi tạo configuration cho dataset MSVD và chạy data encoder
    """
    
    # Tạo config object cho dataset MSVD
    config = Config(dataset='MSVD')
    Loader = config.loader
    
    # Chạy toàn bộ pipeline trích xuất đặc trưng
    data_encoder(Loader)