"""Extract independent ingredient and indication pairs from the CHiP drug leaflets."""

import hashlib
import re

import numpy as np
from scipy.sparse.csgraph import connected_components

from .data import DATA, vocabulary

PARQUET = DATA / "external/metadata.parquet"
DIGEST = "76b84d1e3f90752bf92db9f59bdda2f74abf58029e80964a7d8f55180495bcd3"
URL = "https://huggingface.co/api/datasets/szk123/chip-2025/parquet/default/train/0.parquet"

# Match surface forms. Do not treat excipients, adverse reactions or warnings as features.
HERB_ALIASES = {
    "黄耆": "黄芪",
    "元胡": "延胡索",
    "北芪": "黄芪",
    "枸杞": "枸杞子",
    "丹皮": "牡丹皮",
    "山萸肉": "山茱萸",
    "生地": "生地黄",
    "熟地": "熟地黄",
    "制首乌": "制何首乌",
    "川贝": "川贝母",
    "浙贝": "浙贝母",
    "枣仁": "酸枣仁",
    "破故纸": "补骨脂",
    "淮山": "山药",
    "白芍药": "白芍",
    "赤芍药": "赤芍",
    "云苓": "茯苓",
}
ALIASES = {
    "头晕": "眩晕 头眩",
    "头痛": "头疼",
    "食欲不振": "食欲减退 食少 纳差 不思饮食 食欲不佳 饮食减少",
    "咽喉痛": "咽痛 咽喉肿痛 咽喉疼痛",
    "咽干": "咽喉干燥",
    "气喘": "喘息 喘咳 喘促",
    "口渴": "口干",
    "疲乏": "乏力 疲劳 倦怠 神疲",
    "四肢麻木": "肢体麻木 手足麻木 肢麻",
    "胃痛": "胃脘疼痛 胃脘痛",
    "心悸": "心慌 怔忡 心悸不宁",
    "胸闷": "胸部憋闷 胸中憋闷 胸痹",
    "不寐": "失眠 入睡困难",
    "腹泻": "泄泻 泄泄 水泻",
    "大便溏": "便溏 大便稀溏",
    "关节疼痛": "关节痛 关节肿痛 关节酸痛",
    "咳痰": "痰多 咯痰",
    "须发早白": "须发早白 须发早灰",
    "腰膝无力": "腰膝酸软 腰膝酸痛",
    "呕吐": "呕逆",
    "恶心": "恶心欲吐",
    "浮肿": "水肿",
    "咳血": "咯血",
    "便血": "大便出血",
    "大便秘结": "便秘 大便干结",
    "经行腹痛": "痛经",
    "皮肤瘙痒": "皮肤搔痒 瘙痒",
    "月经过多": "经量过多",
    "鼻衄": "鼻出血",
    "牙痛": "牙疼",
    "感冒": "伤风",
    "烦躁": "烦燥",
    "白带": "带下",
    "目昏": "目暗 视物模糊 目花",
}


def extract(rows, *, symptom_aliases=None):
    if symptom_aliases is None:
        symptom_aliases = ALIASES
    herbs = vocabulary("items")
    symptoms = vocabulary("symptoms")
    mapping = {h: i for i, h in enumerate(herbs) if len(h) > 1}
    mapping.update({a: herbs.index(h) for a, h in HERB_ALIASES.items() if h in herbs})
    pattern = re.compile("|".join(sorted(mapping, key=len, reverse=True)))
    phrases = [
        (i, [s] + symptom_aliases.get(s, "").split()) for i, s in enumerate(symptoms)
    ]
    groups = {}
    seen = set()
    for _, output in rows:
        m = re.search(
            r"成[份分][:：](.*?);适应症[:：](.*?);用法用量", output, re.DOTALL
        )
        if not m:
            continue
        ing, desc = m.groups()
        ing = re.split("辅料|赋形剂|包衣材料", ing)[0]
        if (ing, desc) in seen:
            continue
        seen.add((ing, desc))
        ids = tuple(sorted({mapping[h] for h in pattern.findall(ing)}))
        if len(ids) < 2 or len(ids) > 40:
            continue
        syms = {i for i, words in phrases if any(w in desc for w in words)}
        if syms:
            groups.setdefault(ids, set()).update(syms)
    bag = np.zeros((len(groups), len(symptoms)), np.uint8)
    target = np.zeros((len(groups), len(herbs)), np.uint8)
    for i, ids in enumerate(sorted(groups)):
        target[i, list(ids)] = 1
        bag[i, list(groups[ids])] = 1
    return bag, target


def groups_for(target):
    # Merge near copies into one component to prevent product variants crossing folds.
    count = target.sum(1)
    overlap = target @ target.T
    adjacency = overlap >= 0.70 * (count[:, None] + count[None, :] - overlap)
    return connected_components(adjacency, directed=False)[1]


def prepare(download=False):
    import duckdb

    if not PARQUET.exists() and download:
        from urllib.request import urlopen

        with urlopen(URL, timeout=120) as response:
            blob = response.read()
        if hashlib.sha256(blob).hexdigest() != DIGEST:
            raise ValueError(
                "Download differs from the reference parquet. Check the source version."
            )
        PARQUET.parent.mkdir(parents=True, exist_ok=True)
        PARQUET.write_bytes(blob)
    if hashlib.sha256(PARQUET.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(
            "Parquet digest mismatch. Use the source snapshot documented in README."
        )
    rows = duckdb.execute(
        """SELECT input, output FROM read_parquet(?)
        WHERE starts_with(instruction, '请给出以下药品的用药说明')""",
        [str(PARQUET)],
    ).fetchall()

    # Build CV components on the original extended vocabulary, then drop every
    # alias-only example. No symptom aliases are used for training the ranker.
    _, expanded = extract(rows)
    x, y = extract(rows, symptom_aliases={})
    lookup = {row.tobytes(): i for i, row in enumerate(expanded)}
    indices = [lookup[row.tobytes()] for row in y]
    groups = groups_for(expanded.astype("f"))[indices]
    if (len(rows), len(expanded), len(x)) != (114197, 4031, 3503):
        raise ValueError(
            f"Unexpected input sizes: {len(rows)}, {len(expanded)}, {len(x)}"
        )
    dest = DATA / "leaflets.npz"
    np.savez_compressed(dest, x=x, y=y, groups=groups, sha256=DIGEST)
    print(
        f"Leaflets: {len(rows)} -> {len(x)} compositions, {len(np.unique(groups))} CV groups"
    )
