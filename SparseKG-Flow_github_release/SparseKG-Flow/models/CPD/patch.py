"""
知识图谱补丁脚本
为已有的knowledge_graph添加UniProt ID字段

功能:
1. 读取现有的nodes.json
2. 为每个target查询UniProt ID
3. 更新nodes.json和hetero_graph.pt
"""

import json
import os
import torch
import requests
import time
from tqdm import tqdm
import pickle


class KnowledgeGraphPatcher:
    """为知识图谱添加UniProt ID"""

    def __init__(self, graph_dir: str = "./knowledge_graph"):
        self.graph_dir = graph_dir
        self.nodes = None
        self.edges = None

        # API配置
        self.chembl_base_url = "https://www.ebi.ac.uk/chembl/api/data"
        self.uniprot_base_url = "https://rest.uniprot.org/uniprotkb"

        # 缓存
        self.cache_file = os.path.join(graph_dir, "uniprot_cache.pkl")
        self.cache = {}

        self._load_existing_data()
        self._load_cache()

    def _load_existing_data(self):
        """加载现有的知识图谱数据"""
        nodes_file = os.path.join(self.graph_dir, 'nodes.json')
        edges_file = os.path.join(self.graph_dir, 'edges.json')

        with open(nodes_file, 'r', encoding='utf-8') as f:
            self.nodes = json.load(f)

        with open(edges_file, 'r', encoding='utf-8') as f:
            self.edges = json.load(f)

        print(f"✓ 已加载知识图谱: {self.graph_dir}")
        print(f"  - 靶点数量: {len(self.nodes['target'])}")

    def _load_cache(self):
        """加载缓存"""
        if os.path.exists(self.cache_file):
            with open(self.cache_file, 'rb') as f:
                self.cache = pickle.load(f)
            print(f"✓ 已加载缓存: {len(self.cache)} 条记录")

    def _save_cache(self):
        """保存缓存"""
        with open(self.cache_file, 'wb') as f:
            pickle.dump(self.cache, f)
        print(f"✓ 缓存已保存: {len(self.cache)} 条记录")

    def query_uniprot_from_chembl(self, chembl_id: str) -> str:
        """
        从ChEMBL查询UniProt ID

        Args:
            chembl_id: ChEMBL靶点ID (如CHEMBL203)

        Returns:
            uniprot_id: UniProt ID (如P00533) 或 None
        """
        # 检查缓存
        if chembl_id in self.cache:
            return self.cache[chembl_id]

        try:
            # 查询ChEMBL API
            url = f"{self.chembl_base_url}/target/{chembl_id}.json"
            response = requests.get(url, timeout=10)

            if response.status_code != 200:
                print(f"  ⚠ ChEMBL查询失败: {chembl_id} (status {response.status_code})")
                self.cache[chembl_id] = None
                return None

            data = response.json()

            # 提取UniProt交叉引用
            components = data.get('target_components', [])
            if not components:
                print(f"  ⚠ 无target_components: {chembl_id}")
                self.cache[chembl_id] = None
                return None

            xrefs = components[0].get('target_component_xrefs', [])

            for ref in xrefs:
                if ref.get('xref_src_db') == 'UniProt':
                    uniprot_id = ref.get('xref_id')
                    self.cache[chembl_id] = uniprot_id
                    return uniprot_id

            print(f"  ⚠ 未找到UniProt引用: {chembl_id}")
            self.cache[chembl_id] = None
            return None

        except Exception as e:
            print(f"  ⚠ 查询异常: {chembl_id}, {str(e)}")
            self.cache[chembl_id] = None
            return None

    def query_uniprot_from_gene_name(self, gene_name: str, organism: str = "Homo sapiens") -> str:
        """
        从基因名查询UniProt ID

        Args:
            gene_name: 基因名 (如EGFR, PSMB5)
            organism: 物种名

        Returns:
            uniprot_id: UniProt ID 或 None
        """
        cache_key = f"gene_{gene_name}_{organism}"

        # 检查缓存
        if cache_key in self.cache:
            return self.cache[cache_key]

        try:
            # 使用UniProt搜索API
            query = f"(gene:{gene_name}) AND (organism_name:\"{organism}\")"
            url = f"{self.uniprot_base_url}/search"
            params = {
                'query': query,
                'format': 'json',
                'size': 1
            }

            response = requests.get(url, params=params, timeout=10)

            if response.status_code != 200:
                print(f"  ⚠ UniProt搜索失败: {gene_name}")
                self.cache[cache_key] = None
                return None

            data = response.json()
            results = data.get('results', [])

            if results:
                uniprot_id = results[0].get('primaryAccession')
                self.cache[cache_key] = uniprot_id
                return uniprot_id
            else:
                print(f"  ⚠ 未找到UniProt ID: {gene_name} ({organism})")
                self.cache[cache_key] = None
                return None

        except Exception as e:
            print(f"  ⚠ 查询异常: {gene_name}, {str(e)}")
            self.cache[cache_key] = None
            return None

    def add_uniprot_ids(self):
        """为所有target添加UniProt ID"""
        print("\n" + "=" * 80)
        print("为靶点添加UniProt ID")
        print("=" * 80)

        total_targets = len(self.nodes['target'])
        success_count = 0

        for target_id, target_info in tqdm(self.nodes['target'].items(), desc="处理靶点"):
            source = target_info.get('source')
            uniprot_id = None

            # 情况1: ChEMBL来源的靶点
            if source == 'chembl':
                chembl_id = target_info.get('chembl_id')
                if chembl_id:
                    uniprot_id = self.query_uniprot_from_chembl(chembl_id)
                    time.sleep(0.3)  # 避免请求过快

            # 情况2: metadata来源的靶点（通常只有基因名）
            elif source == 'metadata':
                gene_name = target_info.get('name')
                if gene_name:
                    # 默认假设是人类基因
                    organism = target_info.get('organism', 'Homo sapiens')
                    uniprot_id = self.query_uniprot_from_gene_name(gene_name, organism)
                    time.sleep(0.3)

            # 保存结果
            if uniprot_id:
                target_info['uniprot_id'] = uniprot_id
                success_count += 1
            else:
                target_info['uniprot_id'] = None

            # 每10个保存一次缓存
            if (list(self.nodes['target'].keys()).index(target_id) + 1) % 10 == 0:
                self._save_cache()

        # 最终保存
        self._save_cache()

        print(f"\n统计:")
        print(f"  - 总靶点数: {total_targets}")
        print(f"  - 成功找到UniProt ID: {success_count} ({success_count / total_targets * 100:.1f}%)")
        print(f"  - 未找到UniProt ID: {total_targets - success_count}")

    def save_updated_graph(self):
        """保存更新后的知识图谱"""
        print("\n" + "=" * 80)
        print("保存更新后的知识图谱")
        print("=" * 80)

        # 1. 保存更新后的nodes.json
        nodes_file = os.path.join(self.graph_dir, 'nodes.json')
        with open(nodes_file, 'w', encoding='utf-8') as f:
            json.dump(self.nodes, f, indent=2, ensure_ascii=False)
        print(f"✓ 已更新: {nodes_file}")

        # 2. 更新hetero_graph.pt中的元数据
        graph_file = os.path.join(self.graph_dir, 'hetero_graph.pt')
        if os.path.exists(graph_file):
            hetero_data = torch.load(graph_file)

            # 更新target元数据
            hetero_data.target_metadata = list(self.nodes['target'].values())

            torch.save(hetero_data, graph_file)
            print(f"✓ 已更新: {graph_file}")

    def print_sample_results(self, n_samples: int = 10):
        """打印样本结果"""
        print("\n" + "=" * 80)
        print(f"样本结果 (前{n_samples}个靶点)")
        print("=" * 80)

        for i, (target_id, target_info) in enumerate(list(self.nodes['target'].items())[:n_samples]):
            print(f"\n{i + 1}. {target_id}")
            print(f"   名称: {target_info.get('name')}")
            print(f"   来源: {target_info.get('source')}")
            print(f"   UniProt ID: {target_info.get('uniprot_id', 'None')}")
            if target_info.get('chembl_id'):
                print(f"   ChEMBL ID: {target_info.get('chembl_id')}")

    def run(self):
        """运行完整的补丁流程"""
        print("""
        ╔══════════════════════════════════════════════════════════════════════════╗
        ║                  知识图谱 UniProt ID 补丁                                 ║
        ╚══════════════════════════════════════════════════════════════════════════╝
        """)

        # Step 1: 添加UniProt ID
        self.add_uniprot_ids()

        # Step 2: 保存更新后的图谱
        self.save_updated_graph()

        # Step 3: 打印样本结果
        self.print_sample_results()

        print("\n" + "=" * 80)
        print("✓ 补丁完成！")
        print("=" * 80)


# ============================================================================
# 修复后的知识图谱构建脚本（关键部分）
# ============================================================================

def fixed_query_uniprot_id(chembl_target_id: str) -> str:
    """
    修复后的UniProt ID查询函数

    这个函数应该替换原build_knowledge_graph.py中的query_uniprot_id方法
    """
    try:
        # 通过ChEMBL API获取靶点详情
        chembl_base_url = "https://www.ebi.ac.uk/chembl/api/data"
        target_url = f"{chembl_base_url}/target/{chembl_target_id}.json"
        response = requests.get(target_url, timeout=10)

        if response.status_code != 200:
            return None

        data = response.json()

        # 提取UniProt交叉引用
        components = data.get('target_components', [])
        if not components:
            return None

        cross_refs = components[0].get('target_component_xrefs', [])

        for ref in cross_refs:
            if ref.get('xref_src_db') == 'UniProt':
                uniprot_id = ref.get('xref_id')
                return uniprot_id

        return None

    except Exception as e:
        print(f"  ⚠ UniProt ID查询异常: {str(e)}")
        return None


# ============================================================================
# 使用示例
# ============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="为知识图谱添加UniProt ID")
    parser.add_argument(
        '--graph_dir',
        type=str,
        default='./knowledge_graph',
        help='知识图谱目录'
    )
    args = parser.parse_args()

    # 运行补丁
    patcher = KnowledgeGraphPatcher(graph_dir=args.graph_dir)
    patcher.run()

    # 验证结果
    print("\n" + "=" * 80)
    print("验证结果")
    print("=" * 80)

    with_uniprot = sum(1 for t in patcher.nodes['target'].values() if t.get('uniprot_id'))
    total = len(patcher.nodes['target'])

    print(f"有UniProt ID的靶点: {with_uniprot}/{total} ({with_uniprot / total * 100:.1f}%)")

    # 按来源统计
    chembl_with_uniprot = sum(
        1 for t in patcher.nodes['target'].values()
        if t.get('source') == 'chembl' and t.get('uniprot_id')
    )
    chembl_total = sum(
        1 for t in patcher.nodes['target'].values()
        if t.get('source') == 'chembl'
    )

    metadata_with_uniprot = sum(
        1 for t in patcher.nodes['target'].values()
        if t.get('source') == 'metadata' and t.get('uniprot_id')
    )
    metadata_total = sum(
        1 for t in patcher.nodes['target'].values()
        if t.get('source') == 'metadata'
    )

    print(f"\nChEMBL来源: {chembl_with_uniprot}/{chembl_total} ({chembl_with_uniprot / chembl_total * 100:.1f}%)")
    print(
        f"Metadata来源: {metadata_with_uniprot}/{metadata_total} ({metadata_with_uniprot / metadata_total * 100:.1f}%)")