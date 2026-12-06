import os, tempfile, numpy as np
from armmirnet.features import load_arm_map, arm_features, select_hairpins_in_fold

GFF = """##gff-version 3
chr1\t.\tmiRNA_primary_transcript\t100\t180\t.\t+\t.\tID=MI0000001;Alias=MI0000001;Name=hsa-mir-x
chr1\t.\tmiRNA\t105\t126\t.\t+\t.\tID=MIMAT0000001;Alias=MIMAT0000001;Name=hsa-miR-x-5p;Derives_from=MI0000001
chr1\t.\tmiRNA\t150\t171\t.\t+\t.\tID=MIMAT0000002;Alias=MIMAT0000002;Name=hsa-miR-x-3p;Derives_from=MI0000001
chr1\t.\tmiRNA_primary_transcript\t300\t380\t.\t+\t.\tID=MI0000002;Alias=MI0000002;Name=hsa-mir-y
chr1\t.\tmiRNA\t305\t326\t.\t+\t.\tID=MIMAT0000003;Alias=MIMAT0000003;Name=hsa-miR-y;Derives_from=MI0000002
"""
ISO = """miRNA_ID\tisoform_coords\tread_count\treads_per_million_miRNA_mapped\tcross-mapped\tmiRNA_region
hsa-mir-x\tc\t10\t30.0\tN\tmature,MIMAT0000001
hsa-mir-x\tc\t5\t10.0\tN\tmature,MIMAT0000001
hsa-mir-x\tc\t3\t8.0\tN\tmature,MIMAT0000002
hsa-mir-x\tc\t9\t99.0\tN\tprecursor
"""
def test_features():
    d = tempfile.mkdtemp()
    g, i = os.path.join(d, "hsa.gff3"), os.path.join(d, "iso.txt")
    open(g, "w").write(GFF); open(i, "w").write(ISO)
    am = load_arm_map(g)
    assert list(am) == ["hsa-mir-x"]                     # hsa-mir-y has one arm only
    f = arm_features(i, am, ["hsa-mir-x"])
    assert np.isclose(f[0, 0], (40 + 1) / (48 + 2))      # precursor reads ignored
    assert np.isclose(f[0, 1], np.log2(49)) and f[0, 2] == 1.0
    X = np.random.rand(40, 5, 3).astype("float32"); y = np.repeat([0, 1], 20); X[y == 1, 2, 0] += 1
    assert select_hairpins_in_fold(X, y, top_m=1)[0] == 2

if __name__ == "__main__":
    test_features(); print("feature tests passed")
