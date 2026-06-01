import os

folder_path = r""
img_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']

files = [f for f in os.listdir(folder_path)
         if os.path.splitext(f)[1].lower() in img_extensions]

# 排序保证顺序可控
files.sort()

counter = 1
for f in files:
    ext = os.path.splitext(f)[1].lower()

    # 找到下一个可用的新名字
    while True:
        new_name = f"GT_{counter}{ext}"
        new_path = os.path.join(folder_path, new_name)
        if not os.path.exists(new_path):
            break
        counter += 1

    old_path = os.path.join(folder_path, f)
    if old_path != new_path:  # 避免自己重命名自己
        os.rename(old_path, new_path)
        print(f"Renamed {f} -> {new_name}")

    counter += 1  # 下一个编号