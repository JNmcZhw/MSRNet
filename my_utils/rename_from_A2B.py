import os

folder_path = r""

# 支持的图像后缀
img_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']

# 获取文件夹内所有文件，按名字排序
files = sorted(os.listdir(folder_path))

count = 1
for file_name in files:
    # 获取文件后缀
    ext = os.path.splitext(file_name)[1].lower()
    if ext in img_extensions:
        # 新文件名
        new_name = f"GT_{count}{ext}"
        old_path = os.path.join(folder_path, file_name)
        new_path = os.path.join(folder_path, new_name)
        os.rename(old_path, new_path)
        print(f"Renamed {file_name} -> {new_name}")
        count += 1

print("Renaming completed!")