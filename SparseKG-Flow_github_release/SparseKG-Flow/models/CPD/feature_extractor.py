"""
MolFormer 和 ESM-2 特征提取工具
用于CPD模型的药物和蛋白质编码

功能：
1. MolFormer: 从SMILES提取药物化学特征
2. ESM-2: 从蛋白质序列提取靶点特征
3. 批量处理和缓存机制
"""

import torch
import torch.nn as nn
from typing import List, Dict, Optional, Union
import numpy as np
from tqdm import tqdm
import os
import pickle


# ============================================================================
# MolFormer Feature Extractor
# ============================================================================

class MolFormerExtractor:
    """
    MolFormer 特征提取器
    从SMILES字符串提取768维药物化学特征
    """

    def __init__(
            self,
            model_name: str = "ibm/MoLFormer-XL-both-10pct",
            device: str = "cuda" if torch.cuda.is_available() else "cpu",
            batch_size: int = 32
    ):
        """
        Args:
            model_name: HuggingFace模型名称
            device: 运行设备
            batch_size: 批处理大小
        """
        self.device = device
        self.batch_size = batch_size

        try:
            from transformers import AutoModel, AutoTokenizer

            print(f"加载 MolFormer 模型: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True
            )
            self.model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True,
                deterministic_eval=True
            )
            self.model.to(device)
            self.model.eval()

            print(f"✓ MolFormer 加载成功，设备: {device}")

        except ImportError:
            raise ImportError(
                "需要安装 transformers: pip install transformers"
            )

    @torch.no_grad()
    def extract_single(self, smiles: str) -> np.ndarray:
        """
        提取单个SMILES的特征

        Args:
            smiles: SMILES字符串

        Returns:
            feature: [768] 特征向量
        """
        # Tokenize
        inputs = self.tokenizer(
            smiles,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(self.device)

        # Extract features
        outputs = self.model(**inputs)

        # 使用CLS token的表示
        features = outputs.pooler_output  # [1, 768]

        return features.cpu().numpy()[0]

    @torch.no_grad()
    def extract_batch(self, smiles_list: List[str]) -> np.ndarray:
        """
        批量提取SMILES特征

        Args:
            smiles_list: SMILES字符串列表

        Returns:
            features: [N, 768] 特征矩阵
        """
        all_features = []

        for i in tqdm(range(0, len(smiles_list), self.batch_size),
                      desc="MolFormer提取"):
            batch = smiles_list[i:i + self.batch_size]

            # Tokenize batch
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(self.device)

            # Extract features
            outputs = self.model(**inputs)
            features = outputs.pooler_output  # [batch, 768]

            all_features.append(features.cpu().numpy())

        return np.vstack(all_features)

    def extract_and_save(
            self,
            smiles_dict: Dict[str, str],
            save_path: str
    ):
        """
        提取并保存药物特征

        Args:
            smiles_dict: {drug_id: smiles} 字典
            save_path: 保存路径 (.pt 或 .pkl)
        """
        features_dict = {}

        drug_ids = list(smiles_dict.keys())
        smiles_list = [smiles_dict[drug_id] for drug_id in drug_ids]

        print(f"提取 {len(smiles_list)} 个药物的MolFormer特征...")
        features = self.extract_batch(smiles_list)

        for drug_id, feat in zip(drug_ids, features):
            features_dict[drug_id] = torch.from_numpy(feat)

        # 保存
        if save_path.endswith('.pt'):
            torch.save(features_dict, save_path)
        else:
            with open(save_path, 'wb') as f:
                pickle.dump(features_dict, f)

        print(f"✓ MolFormer特征已保存: {save_path}")
        print(f"  共 {len(features_dict)} 个药物，每个维度: 768")


# ============================================================================
# ESM-2 Feature Extractor
# ============================================================================

class ESM2Extractor:
    """
    ESM-2 特征提取器
    从蛋白质序列提取1280维靶点特征
    """

    def __init__(
            self,
            model_name: str = "facebook/esm2_t33_650M_UR50D",
            device: str = "cuda" if torch.cuda.is_available() else "cpu",
            batch_size: int = 4,  # ESM-2较大，batch_size较小
            repr_layer: int = 33  # 使用第33层（最后一层）
    ):
        """
        Args:
            model_name: HuggingFace模型名称
            device: 运行设备
            batch_size: 批处理大小
            repr_layer: 使用哪一层的表示
        """
        self.device = device
        self.batch_size = batch_size
        self.repr_layer = repr_layer

        try:
            from transformers import AutoTokenizer, EsmModel

            print(f"加载 ESM-2 模型: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = EsmModel.from_pretrained(model_name)
            self.model.to(device)
            self.model.eval()

            print(f"✓ ESM-2 加载成功，设备: {device}")

        except ImportError:
            raise ImportError(
                "需要安装 transformers: pip install transformers"
            )

    @torch.no_grad()
    def extract_single(self, sequence: str) -> np.ndarray:
        """
        提取单个蛋白质序列的特征

        Args:
            sequence: 蛋白质序列（氨基酸序列）

        Returns:
            feature: [1280] 特征向量
        """
        # Tokenize
        inputs = self.tokenizer(
            sequence,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024  # ESM-2支持最长1024
        ).to(self.device)

        # Extract features
        outputs = self.model(**inputs, output_hidden_states=True)

        # 使用指定层的表示，取序列平均
        hidden_states = outputs.hidden_states[self.repr_layer]  # [1, seq_len, 1280]

        # 平均池化（忽略padding）
        attention_mask = inputs['attention_mask']
        mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size())
        sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        features = sum_embeddings / sum_mask  # [1, 1280]

        return features.cpu().numpy()[0]

    @torch.no_grad()
    def extract_batch(self, sequences: List[str]) -> np.ndarray:
        """
        批量提取蛋白质特征

        Args:
            sequences: 蛋白质序列列表

        Returns:
            features: [N, 1280] 特征矩阵
        """
        all_features = []

        for i in tqdm(range(0, len(sequences), self.batch_size),
                      desc="ESM-2提取"):
            batch = sequences[i:i + self.batch_size]

            # Tokenize batch
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024
            ).to(self.device)

            # Extract features
            outputs = self.model(**inputs, output_hidden_states=True)
            hidden_states = outputs.hidden_states[self.repr_layer]

            # 平均池化
            attention_mask = inputs['attention_mask']
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size())
            sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            features = sum_embeddings / sum_mask  # [batch, 1280]

            all_features.append(features.cpu().numpy())

        return np.vstack(all_features)

    def extract_and_save(
            self,
            sequences_dict: Dict[str, str],
            save_path: str
    ):
        """
        提取并保存蛋白质特征

        Args:
            sequences_dict: {target_id: sequence} 字典
            save_path: 保存路径 (.pt 或 .pkl)
        """
        features_dict = {}

        target_ids = list(sequences_dict.keys())
        sequences = [sequences_dict[tid] for tid in target_ids]

        print(f"提取 {len(sequences)} 个靶点的ESM-2特征...")
        features = self.extract_batch(sequences)

        for target_id, feat in zip(target_ids, features):
            features_dict[target_id] = torch.from_numpy(feat)

        # 保存
        if save_path.endswith('.pt'):
            torch.save(features_dict, save_path)
        else:
            with open(save_path, 'wb') as f:
                pickle.dump(features_dict, f)

        print(f"✓ ESM-2特征已保存: {save_path}")
        print(f"  共 {len(features_dict)} 个靶点，每个维度: 1280")


# ============================================================================
# 知识图谱特征预处理Pipeline
# ============================================================================

class KnowledgeGraphFeaturePreprocessor:
    """
    知识图谱特征预处理器
    整合MolFormer和ESM-2，为知识图谱生成完整的节点特征
    """

    def __init__(
            self,
            knowledge_graph_dir: str,
            output_dir: str = "./kg_features",
            device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Args:
            knowledge_graph_dir: 知识图谱目录
            output_dir: 特征保存目录
            device: 运行设备
        """
        self.kg_dir = knowledge_graph_dir
        self.output_dir = output_dir
        self.device = device

        os.makedirs(output_dir, exist_ok=True)

        # 加载知识图谱元数据
        import json
        with open(os.path.join(self.kg_dir, 'nodes.json'), 'r') as f:
            self.nodes = json.load(f)

        print(f"✓ 加载知识图谱: {self.kg_dir}")
        print(f"  - 药物: {len(self.nodes['drug'])}")
        print(f"  - 靶点: {len(self.nodes['target'])}")
        print(f"  - 通路: {len(self.nodes['pathway'])}")

    def extract_drug_features(self):
        """提取所有药物的MolFormer特征"""
        print("\n" + "=" * 80)
        print("Step 1: 提取药物特征 (MolFormer)")
        print("=" * 80)

        # 准备SMILES字典
        smiles_dict = {}
        for drug_id, drug_info in self.nodes['drug'].items():
            smiles = drug_info.get('smiles')
            if smiles:
                smiles_dict[drug_id] = smiles

        # 提取特征
        extractor = MolFormerExtractor(device=self.device)
        save_path = os.path.join(self.output_dir, 'drug_features_molformer.pt')
        extractor.extract_and_save(smiles_dict, save_path)

        return save_path

    def extract_target_features(self, uniprot_fasta_file: Optional[str] = None):
        """
        提取所有靶点的ESM-2特征

        Args:
            uniprot_fasta_file: UniProt序列文件（可选）
                如果不提供，会使用UniProt API在线查询
        """
        print("\n" + "=" * 80)
        print("Step 2: 提取靶点特征 (ESM-2)")
        print("=" * 80)

        # 准备蛋白质序列
        sequences_dict = {}

        if uniprot_fasta_file and os.path.exists(uniprot_fasta_file):
            # 从FASTA文件读取
            sequences_dict = self._load_sequences_from_fasta(uniprot_fasta_file)
        else:
            # 在线查询UniProt
            print("未提供FASTA文件，将从UniProt在线查询序列...")
            sequences_dict = self._fetch_sequences_from_uniprot()

        if not sequences_dict:
            print("⚠️  未找到任何蛋白质序列，将使用随机特征")
            return None

        # 提取特征
        extractor = ESM2Extractor(device=self.device)
        save_path = os.path.join(self.output_dir, 'target_features_esm2.pt')
        extractor.extract_and_save(sequences_dict, save_path)

        return save_path

    def _load_sequences_from_fasta(self, fasta_file: str) -> Dict[str, str]:
        """从FASTA文件加载序列"""
        from Bio import SeqIO

        sequences = {}
        for record in SeqIO.parse(fasta_file, "fasta"):
            # FASTA header格式: >sp|P00533|EGFR_HUMAN ...
            uniprot_id = record.id.split('|')[1] if '|' in record.id else record.id
            sequences[uniprot_id] = str(record.seq)

        print(f"✓ 从FASTA文件加载 {len(sequences)} 个序列")
        return sequences

    def _fetch_sequences_from_uniprot(self) -> Dict[str, str]:
        """从UniProt API在线查询序列"""
        import requests
        import time

        sequences = {}

        # 收集所有需要查询的UniProt ID
        uniprot_ids = set()
        for target_id, target_info in self.nodes['target'].items():
            # 假设知识图谱中存储了UniProt ID
            uniprot_id = target_info.get('uniprot_id')
            if uniprot_id:
                uniprot_ids.add(uniprot_id)

        print(f"需要查询 {len(uniprot_ids)} 个UniProt ID")

        for uniprot_id in tqdm(uniprot_ids, desc="查询UniProt"):
            try:
                url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"
                response = requests.get(url, timeout=10)

                if response.status_code == 200:
                    # 解析FASTA
                    lines = response.text.strip().split('\n')
                    sequence = ''.join(lines[1:])  # 跳过header行
                    sequences[uniprot_id] = sequence

                time.sleep(0.2)  # 避免过于频繁的请求

            except Exception as e:
                print(f"  ⚠️  查询失败: {uniprot_id}, {str(e)}")

        print(f"✓ 成功查询 {len(sequences)}/{len(uniprot_ids)} 个序列")
        return sequences

        print(f"\n✓ 成功获取 {len(sequences)}/{len(self.nodes['target'])} 个靶点序列")
        return sequences

    def extract_pathway_features(self):
        """
        提取通路特征（简化版）
        使用通路名称的文本嵌入
        """
        print("\n" + "=" * 80)
        print("Step 3: 提取通路特征 (文本嵌入)")
        print("=" * 80)

        from sentence_transformers import SentenceTransformer

        # 使用预训练的文本嵌入模型
        model = SentenceTransformer('all-MiniLM-L6-v2')

        pathway_features = {}
        pathway_ids = []
        pathway_names = []

        for pathway_id, pathway_info in self.nodes['pathway'].items():
            pathway_ids.append(pathway_id)
            pathway_names.append(pathway_info.get('name', 'Unknown pathway'))

        print(f"提取 {len(pathway_names)} 个通路的文本嵌入...")
        embeddings = model.encode(pathway_names, show_progress_bar=True)

        for pathway_id, emb in zip(pathway_ids, embeddings):
            pathway_features[pathway_id] = torch.from_numpy(emb)

        # 保存
        save_path = os.path.join(self.output_dir, 'pathway_features_text.pt')
        torch.save(pathway_features, save_path)

        print(f"✓ 通路特征已保存: {save_path}")
        print(f"  共 {len(pathway_features)} 个通路，每个维度: {embeddings.shape[1]}")

        return save_path

    def run_full_pipeline(self, uniprot_fasta_file: Optional[str] = None):
        """运行完整的特征提取pipeline"""
        print("""
        ╔══════════════════════════════════════════════════════════════════════════╗
        ║              知识图谱特征预处理 Pipeline                                  ║
        ╚══════════════════════════════════════════════════════════════════════════╝
        """)

        results = {}
        # Step 1: 药物特征
        results['drug_features'] = self.extract_drug_features()

        # Step 2: 靶点特征
        results['target_features'] = self.extract_target_features(uniprot_fasta_file)

        # Step 3: 通路特征
        results['pathway_features'] = self.extract_pathway_features()

        print("\n" + "=" * 80)
        print("✓ 特征提取完成！")
        print("=" * 80)
        print("\n生成的文件:")
        for key, path in results.items():
            if path:
                print(f"  - {key}: {path}")

        return results


# ============================================================================
# CLI
# ============================================================================
if __name__ == "__main__":
    import argparse
    import os

    script_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description="Precompute CPD knowledge-graph node features."
    )
    parser.add_argument(
        "--kg_dir",
        default=os.path.join(script_dir, "knowledge_graph"),
        help="Directory containing nodes.json.",
    )
    parser.add_argument(
        "--output_dir",
        default=os.path.join(script_dir, "kg_features"),
        help="Directory for the generated .pt feature caches.",
    )
    parser.add_argument(
        "--uniprot_fasta",
        default=None,
        help="Optional UniProt FASTA file; otherwise sequences are queried online.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    preprocessor = KnowledgeGraphFeaturePreprocessor(
        knowledge_graph_dir=args.kg_dir,
        output_dir=args.output_dir,
        device=args.device,
    )
    preprocessor.run_full_pipeline(uniprot_fasta_file=args.uniprot_fasta)
