from pystrich.datamatrix import DataMatrixEncoder
from PIL import Image, ImageOps
import os

def generate_batch_datamatrix():
    # 循环生成 001 到 020
    for i in range(21, 30):
        # 格式化编号，例如 1 变成 "001"
        num_str = f"{i:03d}"
        # 二维码内容
        dm_content = f"test{num_str}_decode_error"
        # 保存的文件名
        data_dir = os.path.dirname(os.path.abspath(__file__))
        save_filename = os.path.join(data_dir, f"data_test{num_str}.png")

        # 1. 生成 Data Matrix 编码器
        encoder = DataMatrixEncoder(dm_content)

        # 先生成到内存中的临时图片（默认黑码白底）
        temp_path = os.path.join(data_dir, "temp_dm.png")
        encoder.save(temp_path)

        # 2. 判断颜色风格
        if i <= 10:
            # 001-010: 黑码白底，加空白边距后保存
            with Image.open(temp_path) as img:
                bg_color = 255
                padding = 20
                new_size = (img.width + padding * 2, img.height + padding * 2)
                new_img = Image.new("L", new_size, bg_color)
                new_img.paste(img, (padding, padding))
                new_img.save(save_filename)
            os.remove(temp_path)
            print(f"已生成: {save_filename} (内容: {dm_content}, 黑码白底)")
        else:
            # 011-020: 白码白底，加空白边距后保存
            with Image.open(temp_path) as img:
                inverted_img = ImageOps.invert(img.convert("L"))
                bg_color = 255
                padding = 20
                new_size = (inverted_img.width + padding * 2, inverted_img.height + padding * 2)
                new_img = Image.new("L", new_size, bg_color)
                new_img.paste(inverted_img, (padding, padding))
                new_img.save(save_filename)
            os.remove(temp_path)
            print(f"已生成: {save_filename} (内容: {dm_content}, 白码白底)")

    print("\n✅ 全部20张 Data Matrix 码生成完毕！")

if __name__ == "__main__":
    generate_batch_datamatrix()