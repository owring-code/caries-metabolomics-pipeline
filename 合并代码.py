import os
import re

# 配置参数
COMBINED_FILENAME = "Code_for_AI.py"
SRC_DIR = "src"
MAIN_FILE = "main.py"
# 使用特殊的注释标记作为边界，避免与普通注释混淆
DELIMITER_START = "# >>> FILE_START: "
DELIMITER_END = "# <<< FILE_END: "


def merge_files():
    """将 main.py 和 src/ 中的代码合并为一个文件"""
    files_to_merge = []

    # 1. 检查并添加 main.py
    if os.path.exists(MAIN_FILE):
        files_to_merge.append(MAIN_FILE)

    # 2. 检查并按顺序添加 src 中的文件
    if os.path.exists(SRC_DIR):
        src_files = sorted([os.path.join(SRC_DIR, f) for f in os.listdir(SRC_DIR) if f.endswith('.py')])
        files_to_merge.extend(src_files)

    if not files_to_merge:
        print("❌ 未找到任何 Python 文件（main.py 或 src/*.py）。")
        return

    try:
        with open(COMBINED_FILENAME, "w", encoding="utf-8") as outfile:
            for filepath in files_to_merge:
                with open(filepath, "r", encoding="utf-8") as infile:
                    content = infile.read()
                    outfile.write(f"{DELIMITER_START}{filepath}\n")
                    outfile.write(content)
                    if not content.endswith('\n'):
                        outfile.write('\n')
                    outfile.write(f"{DELIMITER_END}{filepath}\n\n")
        print(f"✅ 合并完成！已生成: {COMBINED_FILENAME}")
    except Exception as e:
        print(f"❌ 合并过程中出现错误: {e}")


def split_file():
    """从 Code_for_AI.py 中还原文件结构"""
    if not os.path.exists(COMBINED_FILENAME):
        print(f"❌ 未找到合并文件: {COMBINED_FILENAME}")
        return

    try:
        with open(COMBINED_FILENAME, "r", encoding="utf-8") as infile:
            content = infile.read()

        # 使用正则匹配文件块
        pattern = re.compile(
            rf"{re.escape(DELIMITER_START)}(.*?)\n(.*?)\n{re.escape(DELIMITER_END)}\1",
            re.DOTALL
        )

        matches = pattern.findall(content)

        if not matches:
            print("⚠️ 未在文件中找到有效的代码块标记。")
            return

        for filepath, code in matches:
            # 自动创建必要的文件夹（如 src/）
            os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)

            with open(filepath, "w", encoding="utf-8") as outfile:
                outfile.write(code.strip() + "\n")
            print(f"📦 已还原: {filepath}")

        print("✅ 拆分还原工作全部完成！")
    except Exception as e:
        print(f"❌ 拆分过程中出现错误: {e}")


def main():
    print("--- Python 代码合并/拆分工具 ---")
    print("1. 合并 (Project -> Code_for_AI.py)")
    print("2. 拆分 (Code_for_AI.py -> Project)")
    choice = input("请输入选项 (1/2): ").strip()

    if choice == '1':
        merge_files()
    elif choice == '2':
        split_file()
    else:
        print("❌ 无效输入。")


if __name__ == "__main__":
    main()