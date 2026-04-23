import json

# medical.json拆分为导入neo4j的原始语料

# ===================== 配置参数 =====================
INPUT_FILE = "medical.json"  # 输入文件（每行一个JSON）
OUTPUT_FILE = "input_v3.jsonl"  # 输出文件（JSONL格式，每行一个text对象）


# ====================================================

def process_disease(data):
    """处理单个疾病JSON，返回text列表"""
    result = []
    # 1. 提取desc
    if "desc" in data and data["desc"]:
        result.append({"text": data["desc"]})

    disease_name = data.get("name", "")
    # 定义处理规则：(字段名, 前缀, 是否数组)
    rules = [
        ("symptom", "相关症状有:", True),
        ("get_prob", "发病率为:", False),
        ("easy_get", "多发人群为:", False),
        ("acompany", "并发症有:", True),
        ("cure_department", "就诊科室:", True),
        ("check", "检查项目有:", True),
        ("recommand_drug", "可以通过下列药物治疗:", True),
    ]

    for field, prefix, is_array in rules:
        value = data.get(field)
        # 非空判断
        if not value:
            continue

        # 数组转文本
        if is_array:
            content = "、".join(value)
        else:
            content = value.strip()

        # 拼接文本
        text = f"{disease_name}{prefix}{content}"
        result.append({"text": text})

    return result


def main():
    all_results = []
    # 逐行读取输入文件
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue  # 跳过空行
            try:
                # 解析JSON
                disease_data = json.loads(line)
                # 处理数据
                processed = process_disease(disease_data)
                all_results.extend(processed)
                print(f"✅ 处理完成第 {line_num} 行")
            except json.JSONDecodeError:
                print(f"❌ 第 {line_num} 行JSON格式错误，跳过")
            except Exception as e:
                print(f"❌ 第 {line_num} 行处理失败：{str(e)}")

    # 写入JSONL文件（每行一个对象）
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for item in all_results:
            # 逐行写入，确保JSONL格式
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\n🎉 全部处理完成！共生成 {len(all_results)} 条文本")
    print(f"📁 结果已保存至：{OUTPUT_FILE}")


if __name__ == "__main__":
    main()