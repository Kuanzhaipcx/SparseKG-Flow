import pandas as pd
import numpy as np
import json
import pickle
import requests
import time
from tqdm import tqdm
from collections import defaultdict
import warnings
import re
warnings.filterwarnings('ignore')

# ============================================================================
# 配置参数
# ============================================================================
class Config:
    # 数据路径（CLI 可通过 --metadata / --output_dir 覆盖）
    DRUG_METADATA_PATH = "drug_metadata.csv"
    OUTPUT_DIR = "./knowledge_graph"

    # API配置
    CHEMBL_BASE_URL = "https://www.ebi.ac.uk/chembl/api/data"
    UNIPROT_BASE_URL = "https://rest.uniprot.org/uniprotkb"
    STRING_BASE_URL = "https://string-db.org/api"
    KEGG_BASE_URL = "https://rest.kegg.jp"

    # 查询参数
    MAX_TARGETS_PER_DRUG = 20
    TARGET_CONFIDENCE_THRESHOLD = 5
    REQUEST_DELAY = 0.8
    MAX_RETRIES = 3

    # UniProt设置
    RESOLVE_UNIPROT_PRIMARY = True

    # Pathway来源（全新策略）
    USE_STRING = True       # STRING数据库（推荐）
    USE_KEGG = True         # KEGG通路
    USE_WIKIPATHWAYS = True # WikiPathways

    # SMILES处理
    CANONICALIZE_SMILES = True

    # 缓存配置
    USE_CACHE = True
    CACHE_FILE = "./knowledge_graph/api_cache.pkl"


# ============================================================================
# 工具函数：SMILES标准化
# ============================================================================
def canonicalize_smiles(smiles):
    """标准化SMILES字符串"""
    if not smiles or pd.isna(smiles):
        return None

    try:
        try:
            from rdkit import Chem
            from rdkit.Chem.SaltRemover import SaltRemover
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                remover = SaltRemover()
                mol = remover.StripMol(mol)
                canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
                return canonical
        except ImportError:
            pass

        smiles_clean = smiles
        if '.' in smiles_clean:
            fragments = smiles_clean.split('.')
            smiles_clean = max(fragments, key=len)

        return smiles_clean

    except Exception as e:
        return smiles


# ============================================================================
# 工具函数：API查询（v3.0）
# ============================================================================
class KnowledgeQueryAPI:
    """封装所有外部API查询（v3.0 - STRING版本）"""

    def __init__(self, use_cache=True, cache_file=None):
        self.cache = {}
        self.use_cache = use_cache
        self.cache_file = cache_file
        self.session = requests.Session()

        if use_cache and cache_file:
            try:
                with open(cache_file, 'rb') as f:
                    self.cache = pickle.load(f)
                print(f"✓ 已加载缓存：{len(self.cache)} 条记录")
            except:
                print("✓ 初始化新缓存")

    def save_cache(self):
        """保存缓存到文件"""
        if self.use_cache and self.cache_file:
            import os
            os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
            with open(self.cache_file, 'wb') as f:
                pickle.dump(self.cache, f)

    def _retry_request(self, url, params=None, timeout=15, max_retries=None):
        """带重试的HTTP请求"""
        if max_retries is None:
            max_retries = Config.MAX_RETRIES

        for attempt in range(max_retries):
            try:
                response = self.session.get(url, params=params, timeout=timeout)
                if response.status_code == 200:
                    return response
                elif response.status_code == 429:
                    wait_time = (attempt + 1) * 2
                    time.sleep(wait_time)
                else:
                    return None
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 1.5
                    time.sleep(wait_time)
                else:
                    return None

        return None

    def query_chembl_targets(self, smiles):
        """从ChEMBL查询药物的靶点"""
        if Config.CANONICALIZE_SMILES:
            smiles_canonical = canonicalize_smiles(smiles)
            if not smiles_canonical:
                return []
        else:
            smiles_canonical = smiles

        cache_key = f"chembl_target_{smiles_canonical}"
        if self.use_cache and cache_key in self.cache:
            return self.cache[cache_key]

        try:
            search_url = f"{Config.CHEMBL_BASE_URL}/molecule.json"
            search_methods = [
                {"molecule_structures__canonical_smiles__flexmatch": smiles_canonical},
                {"molecule_structures__canonical_smiles": smiles_canonical},
            ]

            chembl_id = None
            for params in search_methods:
                try:
                    response = self._retry_request(search_url, params=params)
                    if response and response.status_code == 200:
                        data = response.json()
                        if data.get('molecules'):
                            chembl_id = data['molecules'][0]['molecule_chembl_id']
                            break
                except:
                    continue

            if not chembl_id:
                return []

            time.sleep(Config.REQUEST_DELAY)
            activity_url = f"{Config.CHEMBL_BASE_URL}/activity.json"
            params = {"molecule_chembl_id": chembl_id, "limit": Config.MAX_TARGETS_PER_DRUG * 2}
            response = self._retry_request(activity_url, params=params)

            if not response:
                return []

            activities = response.json().get('activities', [])
            targets = []
            seen_targets = set()

            for act in activities:
                target = act.get('target_chembl_id')
                target_name = act.get('target_pref_name', 'Unknown')
                organism = act.get('target_organism', 'Unknown')

                confidence = 0
                if act.get('standard_type') in ['IC50', 'Ki', 'Kd']:
                    confidence += 3
                if act.get('standard_relation') == '=':
                    confidence += 2
                if act.get('assay_type') == 'B':
                    confidence += 2
                if organism == 'Homo sapiens':
                    confidence += 2

                if target and target not in seen_targets and confidence >= Config.TARGET_CONFIDENCE_THRESHOLD:
                    targets.append((target, target_name, confidence, organism))
                    seen_targets.add(target)

            targets.sort(key=lambda x: x[2], reverse=True)
            targets = targets[:Config.MAX_TARGETS_PER_DRUG]

            if self.use_cache:
                self.cache[cache_key] = targets

            return targets

        except Exception as e:
            return []

    def query_uniprot_id(self, chembl_target_id):
        """将ChEMBL靶点ID转换为UniProt ID"""
        cache_key = f"uniprot_primary_{chembl_target_id}"
        if self.use_cache and cache_key in self.cache:
            return self.cache[cache_key]

        try:
            target_url = f"{Config.CHEMBL_BASE_URL}/target/{chembl_target_id}.json"
            response = self._retry_request(target_url)

            if not response:
                return None

            data = response.json()
            target_components = data.get('target_components', [])

            if not target_components:
                return None

            uniprot_id = None
            for component in target_components:
                cross_refs = component.get('target_component_xrefs', [])
                for ref in cross_refs:
                    if ref.get('xref_src_db') == 'UniProt':
                        uniprot_id = ref.get('xref_id')
                        break
                if uniprot_id:
                    break

            if not uniprot_id:
                return None

            # 解析为主要ID
            if Config.RESOLVE_UNIPROT_PRIMARY:
                primary_id = self._resolve_uniprot_primary(uniprot_id)
                if primary_id:
                    uniprot_id = primary_id

            if self.use_cache:
                self.cache[cache_key] = uniprot_id

            return uniprot_id

        except Exception as e:
            return None

    def _resolve_uniprot_primary(self, uniprot_id):
        """解析UniProt ID为主要ID"""
        cache_key = f"uniprot_resolve_{uniprot_id}"
        if self.use_cache and cache_key in self.cache:
            return self.cache[cache_key]

        try:
            uniprot_url = f"{Config.UNIPROT_BASE_URL}/{uniprot_id}.json"
            response = self._retry_request(uniprot_url, timeout=10)

            if response and response.status_code == 200:
                data = response.json()
                primary_accession = data.get('primaryAccession')

                if primary_accession:
                    if primary_accession != uniprot_id:
                        print(f"  ✓ UniProt ID映射: {uniprot_id} → {primary_accession}")

                    if self.use_cache:
                        self.cache[cache_key] = primary_accession

                    return primary_accession

            return uniprot_id

        except Exception as e:
            return uniprot_id

    def query_string_pathways(self, uniprot_id):
        """
        从STRING数据库查询通路（新方法！）
        STRING提供KEGG和GO的通路映射
        """
        cache_key = f"string_{uniprot_id}"
        if self.use_cache and cache_key in self.cache:
            return self.cache[cache_key]

        if not Config.USE_STRING:
            return []

        try:
            # STRING API: 获取蛋白质的功能注释
            enrichment_url = f"{Config.STRING_BASE_URL}/json/enrichment"
            params = {
                "identifiers": uniprot_id,
                "species": 9606,  # 人类
                "caller_identity": "knowledge_graph_builder"
            }

            response = self._retry_request(enrichment_url, params=params, timeout=20)

            if not response:
                return []

            data = response.json()
            pathways = []

            # 解析KEGG和Reactome通路
            for item in data:
                category = item.get('category', '')
                term_id = item.get('term', '')
                description = item.get('description', 'Unknown')
                fdr = item.get('fdr', 1.0)

                # 只保留通路相关的注释
                if category in ['KEGG', 'Reactome', 'WikiPathways']:
                    if fdr < 0.05:  # 统计显著性过滤
                        pathways.append((term_id, description, 'Homo sapiens', f'STRING-{category}'))

            if self.use_cache:
                self.cache[cache_key] = pathways

            return pathways

        except Exception as e:
            print(f"  ⚠ STRING查询异常: {str(e)}")
            return []

    def query_kegg_pathways(self, uniprot_id):
        """
        从KEGG数据库直接查询通路
        KEGG REST API非常稳定
        """
        cache_key = f"kegg_{uniprot_id}"
        if self.use_cache and cache_key in self.cache:
            return self.cache[cache_key]

        if not Config.USE_KEGG:
            return []

        try:
            # Step 1: 通过UniProt查找KEGG基因ID
            uniprot_url = f"{Config.UNIPROT_BASE_URL}/{uniprot_id}.json"
            response = self._retry_request(uniprot_url, timeout=10)

            if not response:
                return []

            data = response.json()

            # 提取KEGG交叉引用
            kegg_gene_id = None
            cross_refs = data.get('uniProtKBCrossReferences', [])
            for ref in cross_refs:
                if ref.get('database') == 'KEGG':
                    kegg_gene_id = ref.get('id')
                    break

            if not kegg_gene_id:
                return []

            # Step 2: 查询该基因的通路
            time.sleep(Config.REQUEST_DELAY)
            kegg_url = f"{Config.KEGG_BASE_URL}/link/pathway/{kegg_gene_id}"
            response = self._retry_request(kegg_url, timeout=15)

            if not response:
                return []

            pathways = []
            lines = response.text.strip().split('\n')

            for line in lines:
                if '\t' in line:
                    gene, pathway_id = line.split('\t')

                    # 获取通路详情
                    time.sleep(0.3)
                    pathway_info_url = f"{Config.KEGG_BASE_URL}/get/{pathway_id}"
                    pathway_response = self._retry_request(pathway_info_url, timeout=10)

                    if pathway_response:
                        pathway_text = pathway_response.text
                        # 解析NAME行
                        for info_line in pathway_text.split('\n'):
                            if info_line.startswith('NAME'):
                                pathway_name = info_line.replace('NAME', '').strip()
                                pathways.append((pathway_id, pathway_name, 'Homo sapiens', 'KEGG'))
                                break

            if self.use_cache:
                self.cache[cache_key] = pathways

            return pathways

        except Exception as e:
            print(f"  ⚠ KEGG查询异常: {str(e)}")
            return []

    def query_all_pathways(self, uniprot_id):
        """
        综合查询所有通路来源（v3.0策略）
        优先级: STRING > KEGG
        """
        all_pathways = []

        # 方法1: STRING（最快，覆盖广）
        if Config.USE_STRING:
            string_pathways = self.query_string_pathways(uniprot_id)
            all_pathways.extend(string_pathways)

            if string_pathways:
                print(f"  ✓ STRING: {len(string_pathways)} 条通路")

        # 方法2: KEGG（补充）
        if Config.USE_KEGG and len(all_pathways) < 5:  # 如果STRING结果少，补充KEGG
            time.sleep(Config.REQUEST_DELAY)
            kegg_pathways = self.query_kegg_pathways(uniprot_id)

            # 去重（避免重复的KEGG通路）
            existing_ids = {pw[0] for pw in all_pathways}
            new_kegg = [pw for pw in kegg_pathways if pw[0] not in existing_ids]
            all_pathways.extend(new_kegg)

            if new_kegg:
                print(f"  ✓ KEGG: {len(new_kegg)} 条通路（新增）")

        return all_pathways


# ============================================================================
# 核心功能：知识库构建
# ============================================================================
class KnowledgeGraphBuilder:
    """构建Drug-Target-Pathway异质图"""

    def __init__(self, drug_metadata_path):
        self.drug_metadata_path = drug_metadata_path
        self.api = KnowledgeQueryAPI(
            use_cache=Config.USE_CACHE,
            cache_file=Config.CACHE_FILE
        )

        self.nodes = {
            'drug': {},
            'target': {},
            'pathway': {}
        }

        self.edges = {
            'drug_target': [],
            'target_pathway': []
        }

    def load_drug_metadata(self):
        """加载drug metadata"""
        print("\n" + "="*80)
        print("Step 1: 加载药物元数据")
        print("="*80)

        df = pd.read_csv(self.drug_metadata_path)
        print(f"✓ 已加载 {len(df)} 个药物")

        # 检测SMILES列
        smiles_col = None
        for col in ['smiles', 'canonical_smiles', 'SMILES']:
            if col in df.columns:
                smiles_col = col
                break

        if not smiles_col:
            raise ValueError("未找到SMILES列")

        if smiles_col != 'smiles':
            df['smiles'] = df[smiles_col]

        # 检测target列
        target_col = None
        for col in ['target', 'targets', 'Target', 'Targets']:
            if col in df.columns:
                target_col = col
                break

        if target_col:
            if target_col != 'target':
                df['target'] = df[target_col]
            has_target = df['target'].notna().sum()
            print(f"✓ 有target信息: {has_target} ({has_target/len(df)*100:.1f}%)")
        else:
            df['target'] = None

        return df

    def build_drug_nodes(self, df):
        """构建药物节点"""
        print("\n" + "="*80)
        print("Step 2: 构建药物节点")
        print("="*80)

        for idx, row in df.iterrows():
            drug_id = f"DRUG_{idx}"
            drug_info = {
                'smiles': row['smiles'],
                'name': row.get('drug', row.get('name', f'Drug_{idx}')),
                'original_index': idx
            }

            if pd.notna(row.get('target')):
                target_str = str(row['target'])
                targets = re.split(r'[;,\s]+', target_str)
                targets = [t.strip() for t in targets if t.strip()]
                drug_info['existing_targets'] = targets
            else:
                drug_info['existing_targets'] = []

            self.nodes['drug'][drug_id] = drug_info

        print(f"✓ 已创建 {len(self.nodes['drug'])} 个药物节点")

    def enrich_targets_and_pathways(self):
        """补全靶点和通路信息（v3.0版本）"""
        print("\n" + "="*80)
        print("Step 3: 查询并补全靶点与通路信息（使用STRING + KEGG）")
        print("="*80)

        stats = {
            'total': len(self.nodes['drug']),
            'with_metadata_targets': 0,
            'need_chembl_query': 0,
            'chembl_success': 0,
            'uniprot_resolved': 0,
            'pathway_success': 0,
            'pathway_sources': defaultdict(int)
        }

        for drug_id, drug_info in tqdm(list(self.nodes['drug'].items()), desc="处理药物"):
            smiles = drug_info['smiles']
            existing_targets = drug_info.get('existing_targets', [])

            all_targets = []

            if existing_targets:
                stats['with_metadata_targets'] += 1
                for target_name in existing_targets:
                    target_id = f"TARGET_{target_name}"
                    if target_id not in self.nodes['target']:
                        self.nodes['target'][target_id] = {
                            'name': target_name,
                            'source': 'metadata'
                        }
                    all_targets.append((target_id, target_name, 9, 'metadata'))

            else:
                stats['need_chembl_query'] += 1
                chembl_targets = self.api.query_chembl_targets(smiles)

                if chembl_targets:
                    stats['chembl_success'] += 1
                    for chembl_id, target_name, confidence, organism in chembl_targets:
                        target_id = f"TARGET_{chembl_id}"
                        if target_id not in self.nodes['target']:
                            self.nodes['target'][target_id] = {
                                'name': target_name,
                                'chembl_id': chembl_id,
                                'organism': organism,
                                'source': 'chembl'
                            }
                        all_targets.append((target_id, target_name, confidence, 'chembl'))

            # 查询pathways
            if all_targets:
                for target_id, target_name, confidence, source in all_targets:
                    self.edges['drug_target'].append((drug_id, target_id, confidence))

                    if source == 'chembl':
                        chembl_id = self.nodes['target'][target_id].get('chembl_id')
                        if chembl_id:
                            uniprot_id = self.api.query_uniprot_id(chembl_id)

                            if uniprot_id:
                                stats['uniprot_resolved'] += 1

                                time.sleep(Config.REQUEST_DELAY)

                                # 使用v3.0的通路查询（STRING + KEGG）
                                pathways = self.api.query_all_pathways(uniprot_id)

                                if pathways:
                                    stats['pathway_success'] += 1

                                    for pathway_id, pathway_name, species, source_name in pathways:
                                        pathway_node_id = f"PATHWAY_{pathway_id}"

                                        if pathway_node_id not in self.nodes['pathway']:
                                            self.nodes['pathway'][pathway_node_id] = {
                                                'pathway_id': pathway_id,
                                                'name': pathway_name,
                                                'species': species,
                                                'source': source_name
                                            }

                                        self.edges['target_pathway'].append((target_id, pathway_node_id))
                                        stats['pathway_sources'][source_name] += 1

            if (list(self.nodes['drug'].keys()).index(drug_id) + 1) % 10 == 0:
                self.api.save_cache()

        self.api.save_cache()

        # 打印统计
        print(f"\n详细统计:")
        print(f"  药物总数: {stats['total']}")
        print(f"  - 使用metadata targets: {stats['with_metadata_targets']}")
        print(f"  - 需要ChEMBL查询: {stats['need_chembl_query']}")
        print(f"  - ChEMBL查询成功: {stats['chembl_success']}/{stats['need_chembl_query']}")
        print(f"  - UniProt ID解析成功: {stats['uniprot_resolved']}")
        print(f"  - 找到pathway的靶点: {stats['pathway_success']}")
        print(f"\n节点统计:")
        print(f"  - 靶点节点: {len(self.nodes['target'])}")
        print(f"  - 通路节点: {len(self.nodes['pathway'])}")
        print(f"\n边统计:")
        print(f"  - Drug-Target边: {len(self.edges['drug_target'])}")
        print(f"  - Target-Pathway边: {len(self.edges['target_pathway'])}")

        if stats['pathway_sources']:
            print(f"\n通路数据来源:")
            for source, count in sorted(stats['pathway_sources'].items(), key=lambda x: x[1], reverse=True):
                print(f"  - {source}: {count} 条")

    def save_knowledge_graph(self, output_dir):
        """保存知识图谱"""
        print("\n" + "="*80)
        print("Step 4: 保存知识图谱")
        print("="*80)

        import os
        os.makedirs(output_dir, exist_ok=True)

        with open(f"{output_dir}/nodes.json", 'w', encoding='utf-8') as f:
            json.dump(self.nodes, f, indent=2, ensure_ascii=False)

        with open(f"{output_dir}/edges.json", 'w', encoding='utf-8') as f:
            json.dump(self.edges, f, indent=2, ensure_ascii=False)

        self._save_pyg_format(output_dir)
        self._generate_statistics_report(output_dir)

        print(f"\n✓ 知识图谱构建完成！")

    def _save_pyg_format(self, output_dir):
        """保存为PyG格式"""
        try:
            import torch
            from torch_geometric.data import HeteroData
        except ImportError:
            print("⚠ PyTorch Geometric未安装，跳过")
            return

        data = HeteroData()

        drug_id_to_idx = {drug_id: idx for idx, drug_id in enumerate(self.nodes['drug'].keys())}
        target_id_to_idx = {target_id: idx for idx, target_id in enumerate(self.nodes['target'].keys())}
        pathway_id_to_idx = {pathway_id: idx for idx, pathway_id in enumerate(self.nodes['pathway'].keys())}

        data['drug'].num_nodes = len(self.nodes['drug'])
        data['target'].num_nodes = len(self.nodes['target'])
        data['pathway'].num_nodes = len(self.nodes['pathway'])

        if self.edges['drug_target']:
            drug_target_edges = torch.tensor([
                [drug_id_to_idx[drug_id], target_id_to_idx[target_id]]
                for drug_id, target_id, _ in self.edges['drug_target']
            ]).t()
            data['drug', 'binds', 'target'].edge_index = drug_target_edges

            confidences = torch.tensor([conf for _, _, conf in self.edges['drug_target']], dtype=torch.float)
            data['drug', 'binds', 'target'].edge_attr = confidences.unsqueeze(-1)

        if self.edges['target_pathway']:
            target_pathway_edges = torch.tensor([
                [target_id_to_idx[target_id], pathway_id_to_idx[pathway_id]]
                for target_id, pathway_id in self.edges['target_pathway']
            ]).t()
            data['target', 'regulates', 'pathway'].edge_index = target_pathway_edges

        data.drug_metadata = list(self.nodes['drug'].values())
        data.target_metadata = list(self.nodes['target'].values())
        data.pathway_metadata = list(self.nodes['pathway'].values())

        data.drug_id_to_idx = drug_id_to_idx
        data.target_id_to_idx = target_id_to_idx
        data.pathway_id_to_idx = pathway_id_to_idx

        torch.save(data, f"{output_dir}/hetero_graph.pt")
        print(f"✓ PyG格式已保存")

    def _generate_statistics_report(self, output_dir):
        """生成统计报告"""
        report = []
        report.append("="*80)
        report.append("知识图谱统计报告 (v3.0 - STRING/KEGG版本)")
        report.append("="*80)
        report.append(f"\n节点统计:")
        report.append(f"  - 药物: {len(self.nodes['drug'])}")
        report.append(f"  - 靶点: {len(self.nodes['target'])}")
        report.append(f"  - 通路: {len(self.nodes['pathway'])}")
        report.append(f"\n边统计:")
        report.append(f"  - Drug-Target: {len(self.edges['drug_target'])}")
        report.append(f"  - Target-Pathway: {len(self.edges['target_pathway'])}")

        pathway_sources = defaultdict(int)
        for pathway_info in self.nodes['pathway'].values():
            source = pathway_info.get('source', 'Unknown')
            pathway_sources[source] += 1

        if pathway_sources:
            report.append(f"\n通路数据来源:")
            for source, count in sorted(pathway_sources.items(), key=lambda x: x[1], reverse=True):
                report.append(f"  - {source}: {count}")

        report_text = "\n".join(report)
        print("\n" + report_text)

        with open(f"{output_dir}/statistics_report.txt", 'w', encoding='utf-8') as f:
            f.write(report_text)
# ============================================================================
# CLI
# ============================================================================
def main():
    import argparse
    import os

    parser = argparse.ArgumentParser(
        description="Build the CPD drug-target-pathway knowledge graph."
    )
    parser.add_argument(
        "--metadata",
        default=None,
        help="Drug metadata CSV (default: drug_metadata.csv next to this script).",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Output directory for nodes.json/edges.json (default: ./knowledge_graph).",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Also render a PNG overview of the heterogeneous graph.",
    )
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    metadata = args.metadata or os.path.join(script_dir, "drug_metadata.csv")
    output_dir = args.output_dir or os.path.join(script_dir, "knowledge_graph")

    Config.DRUG_METADATA_PATH = metadata
    Config.OUTPUT_DIR = output_dir
    Config.CACHE_FILE = os.path.join(output_dir, "api_cache.pkl")

    print("""
    ==========================================================================
      CPD Drug-Target-Pathway Knowledge Graph Builder
      - Drug-target edges: ChEMBL
      - Target-pathway edges: STRING + KEGG
      - UniProt IDs are resolved for ESM-2 feature extraction
    ==========================================================================
    """)

    try:
        builder = KnowledgeGraphBuilder(Config.DRUG_METADATA_PATH)
        df = builder.load_drug_metadata()
        builder.build_drug_nodes(df)
        builder.enrich_targets_and_pathways()
        builder.save_knowledge_graph(Config.OUTPUT_DIR)

        if args.visualize:
            try:
                import matplotlib.pyplot as plt
                import networkx as nx
                import torch
                from torch_geometric.utils import to_networkx

                graph_path = os.path.join(Config.OUTPUT_DIR, "hetero_graph.pt")
                data = torch.load(graph_path, map_location="cpu")
                graph = to_networkx(data.to_homogeneous())
                plt.figure(figsize=(12, 8))
                nx.draw(graph, node_size=50, node_color="lightblue", with_labels=False)
                vis_path = os.path.join(Config.OUTPUT_DIR, "knowledge_graph_vis.png")
                plt.savefig(vis_path, dpi=300)
                plt.close()
                print(f"Saved visualization to {vis_path}")
            except Exception as exc:
                print(f"Visualization skipped: {exc}")

        print("\nKnowledge graph construction finished.")

    except Exception as exc:
        import traceback

        traceback.print_exc()
        raise SystemExit(f"Knowledge graph construction failed: {exc}")


if __name__ == "__main__":
    main()
