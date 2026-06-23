# Bidirectional video captioning with ComplEx-enhanced knowledge and visual features (BiCoV)

## Cài đặt môi trường
    conda env create -f env.yml
    conda activate bicov

## Cấu trúc thư mục dữ liệu
    data/
    ├── dataset/          
        ├── raw_videos/    
        ├── features/    
        ├── complex/    
        ├── dataset.json
        ├── train_list.txt
        ├── val_list.txt
        ├── test_list.txt

## Trích xuất đặc trưng từ video
    python feature_extract.py

## Huấn luyện mô hình
    python train.py

## Link to datasets
    MSR-VTT: https://cove.thecvf.com/datasets/839
    MSVD: https://1drv.ms/f/c/9885907f04ed65f9/Et9Y3tuq975IpPlTQfxSt8QB9-_SidSSZvb4VacpnpYPkg?e=FlMhlm