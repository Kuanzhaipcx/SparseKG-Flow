import pandas as pd  # <--- 新增
import toml
import random
import re
from collections import defaultdict
from typing import List, Dict, Set


def parse_parquet_metadata(parquet_path: str, obs_cell_col: str, obs_drug_col: str, control_names: List[str]):
    """
    解析 Parquet 元数据文件。
    返回: 细胞系列表、药物名到完整字符串的映射、以及所有合法的药物字符串列表
    """
    print(f"正在读取 Parquet 元数据: {parquet_path} ...")

    # 1. 使用 Pandas 读取 Parquet 文件 (只读取必要的列以提高速度)
    try:
        df = pd.read_parquet(parquet_path, columns=[obs_cell_col, obs_drug_col])
    except Exception as e:
        raise ValueError(f"读取 Parquet 文件失败，请检查路径或列名是否正确: {e}")

    # 2. 获取去重后的细胞系和药物列表
    # 转换为字符串以确保兼容性
    all_cell_types = sorted(df[obs_cell_col].astype(str).unique().tolist())
    all_pert_strings = sorted(df[obs_drug_col].astype(str).unique().tolist())

    # 3. 解析药物名称并分组 (逻辑保持不变)
    drug_to_strings = defaultdict(list)
    all_non_control_perts = []  # 存储所有非对照组的完整字符串（带浓度）
    valid_drugs_pool = set()  # 存储纯药物名称

    # 正则：匹配 ['(' 之后，第一个逗号之前的内容，去掉单引号
    # 适配格式: [('DrugName', dose, 'unit')]
    pattern = re.compile(r"\['\('(.+?)',")

    for pert_str in all_pert_strings:
        # 排除对照组 (大小写不敏感)
        is_control = any(c.lower() in pert_str.lower() for c in control_names)

        if is_control:
            continue

        # 提取药物名
        match = pattern.search(pert_str)
        # 如果正则匹配不到（可能是格式不对），就用原字符串作为药名，防止报错
        drug_name = match.group(1) if match else pert_str

        drug_to_strings[drug_name].append(pert_str)
        valid_drugs_pool.add(drug_name)
        all_non_control_perts.append(pert_str)

    print(f"  - 成功解析 Parquet 文件")
    print(f"  - 细胞系总数: {len(all_cell_types)}")
    print(f"  - 药物总数 (不含对照): {len(valid_drugs_pool)}")

    return all_cell_types, drug_to_strings, all_non_control_perts, list(valid_drugs_pool)


def generate_unseen_cells_config(
        data_h5_path: str,  # <--- 注意：这里依然需要 H5 路径，写入 TOML 给训练代码用
        output_path: str,
        dataset_name: str,
        n_test_cells: int,
        metadata
):
    """
    任务 1: 未见细胞系预测 (新症状推荐)
    逻辑: 随机选 N 个细胞系，将它们的【所有药物】放入 Test。
    """
    all_cell_types, _, all_non_control_perts, _ = metadata

    # 随机抽取细胞系
    if len(all_cell_types) < n_test_cells:
        raise ValueError(f"细胞系数量不足 (总数 {len(all_cell_types)} < 需要 {n_test_cells})")

    test_cells = random.sample(all_cell_types, n_test_cells)

    config = {
        "datasets": {dataset_name: data_h5_path},  # 指向实际的数据文件 (H5)
        "training": {dataset_name: "train"},
        "zeroshot": {},
        "fewshot": {}
    }

    print(f"\n[任务 1: 未见细胞] 选中的 {len(test_cells)} 个测试细胞系: {test_cells[:3]}... (等)")

    for cell in test_cells:
        key = f"{dataset_name}.{cell}"
        # 将所有非对照组药物放入 test，训练集只剩 control
        config["fewshot"][key] = {
            "val": [],
            "test": all_non_control_perts
        }

    with open(output_path, "w") as f:
        toml.dump(config, f)
    print(f"  -> 已生成配置文件: {output_path}")


def generate_unseen_drugs_config(
        data_h5_path: str,  # <--- 同样需要 H5 路径
        output_path: str,
        dataset_name: str,
        n_test_drugs: int,
        metadata
):
    """
    任务 2: 未见药物预测 (新药发现)
    逻辑: 随机选 N 个药物，在【所有细胞系】中将这 N 个药物放入 Test。
    """
    all_cell_types, drug_to_strings, _, valid_drugs_list = metadata

    # 随机抽取药物
    if len(valid_drugs_list) < n_test_drugs:
        raise ValueError(f"药物数量不足 (总数 {len(valid_drugs_list)} < 需要 {n_test_drugs})")

    test_drugs = random.sample(valid_drugs_list, n_test_drugs)

    # 获取这 N 个药物对应的所有浓度字符串
    val_drugs_perts_strings = []
    test_drugs_perts_strings = []
    for d_name in test_drugs:
        test_drugs_perts_strings.extend(drug_to_strings[d_name])

    config = {
        "datasets": {dataset_name: data_h5_path},
        "training": {dataset_name: "train"},
        "zeroshot": {},
        "fewshot": {}
    }

    print(f"\n[任务 2: 未见药物] 选中的 {len(test_drugs)} 个测试药物: {test_drugs[:3]}... (等)")

    # 对所有细胞系应用相同的药物划分
    for cell in all_cell_types:
        key = f"{dataset_name}.{cell}"
        config["fewshot"][key] = {
            "val": [],
            "test": test_drugs_perts_strings
        }

    with open(output_path, "w") as f:
        toml.dump(config, f)
    print(f"  -> 已生成配置文件: {output_path}")


# ==========================================
# CLI
# ==========================================
if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(
        description="Generate zeroshot/fewshot task TOMLs from Tahoe-style parquet metadata."
    )
    parser.add_argument("--metadata_parquet", required=True,
                        help="obs metadata parquet with cell and drug columns.")
    parser.add_argument("--data_h5", required=True,
                        help="H5/AnnData directory or file consumed by cell_load.")
    parser.add_argument("--dataset_name", default="tahoe")
    parser.add_argument("--output_dir", default=".")
    parser.add_argument("--obs_cell_col", default="cell_name")
    parser.add_argument("--obs_drug_col", default="drugname_drugconc")
    parser.add_argument("--n_test_cells", type=int, default=10)
    parser.add_argument("--n_test_drugs", type=int, default=50)
    args = parser.parse_args()

    control_names = ["non-targeting", "DMSO_TF", "control", "mismatch"]
    os.makedirs(args.output_dir, exist_ok=True)

    try:
        metadata = parse_parquet_metadata(
            args.metadata_parquet,
            args.obs_cell_col,
            args.obs_drug_col,
            control_names,
        )

        generate_unseen_cells_config(
            data_h5_path=args.data_h5,
            output_path=os.path.join(args.output_dir, "task_unseen_cells.toml"),
            dataset_name=args.dataset_name,
            n_test_cells=args.n_test_cells,
            metadata=metadata,
        )
        generate_unseen_drugs_config(
            data_h5_path=args.data_h5,
            output_path=os.path.join(args.output_dir, "task_unseen_drugs.toml"),
            dataset_name=args.dataset_name,
            n_test_drugs=args.n_test_drugs,
            metadata=metadata,
        )

        print("\nAll task TOMLs generated.")

    except Exception as exc:
        import traceback

        traceback.print_exc()
        raise SystemExit(f"Failed to generate task TOMLs: {exc}")
