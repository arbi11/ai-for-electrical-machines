# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface_hub>=1,<3", "zstandard>=0.23,<1"]
# ///
"""Query or install the data and pretrained models used by the book.

    python3 scripts/download.py --query --chapter all
    uv run scripts/download.py --check --chapter 2
    uv run scripts/download.py --download --chapter 2

The default is an offline query. Installations use the standard Hugging Face
login and verify both the source downloads and the exact files selected.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]


class Asset(NamedTuple):
    source: str
    path: str
    destination: str
    size: int
    sha256: str

    @property
    def local(self):
        return self.destination or self.path

    @property
    def transfer(self):
        if self.source in FILES:
            return (*FILES[self.source], self.path, self.size, self.sha256)
        return (*SNAPSHOT, *ARCHIVES[self.source])


# Frozen inventory from arbi11/compem-book at 6f661c3030666558ed4bb568fa921f12a07b6ebf.
# Match artifacts.json to backup/data_manifest.tsv and the sections' run manifests.
# Each archive is fetched once. Only the named members below are installed.
SNAPSHOT = ("rb1189/compem-book-artifacts", "e3cae2410e5c2d585b74ad21f04b54b8123c6c22")
MIRROR = ("rb1189/research_extender-artifacts", "a32be21c8054de4e149f7d93ca2ec5a17937bbec")
# Chapter 4's published inputs, one plain file per asset (no archive).
DATA = ("rb1189/ai-for-electrical-machines-data", "1a3038b713e6cddbf36ccf350851978310b88ea0")
FILES = {"mirror": MIRROR, "data": DATA}
ARCHIVES = {
    "weights1": ("snapshots/2026-12-11/models-part-01.tar.zst", 514_395_083,
                 "78f5c3a3014b922c36d7585b795f5f25c5b18e694aa674f506b91cc42c6758bf"),
    "weights2": ("snapshots/2026-12-11/models-part-02.tar.zst", 186_218_222,
                 "2ac6d4cb3c70e6bad05464e2f6997f6f46bdd2aedc54e6b93c467dceae4ff8f9"),
    "results1": ("snapshots/2026-12-11/pinned-run-artifacts-part-01.tar.zst", 476_939_938,
                 "dd04d0fa52cdf5fb3585579e3393d18660f661ed6dc07a79180543659d08a3d7"),
    "results2": ("snapshots/2026-12-11/pinned-run-artifacts-part-02.tar.zst", 129_901_137,
                 "64c929fc030e9540c7f23f6e6cc24df54d85635b48178260ce407176754c5000"),
    "transformer": ("snapshots/2026-12-30/update-39.tar.zst", 950_362_254,
                    "fe45073f42fffc7dc84868c78e41f189b078f6f2f356cafcc8746fa5b56bcd02"),
    "motor": ("snapshots/2026-12-30/update-38.tar.zst", 869_366_396,
                 "aac8198029b92e6bd0fb7345a6454c347c5119b138c266da21a1404b9e88cf92"),
    "motorfem": ("snapshots/2026-12-30/update-34.tar.zst", 1_917_660_799,
                 "2595ddb9d4d0dab921c3ab8e23d8e404dfabda3f83d3fbd3b501b1db59bf1aca"),
    "maps": ("snapshots/2026-12-28/update-32.tar.zst", 168_101_903,
                 "8c89018a22a6fbc23f70b8e6ad53938c1697d8211859072a1c94418165985ee2"),
}

# FEMM's solutions of the 99 test motors, which Section 2.6 compares with the rebuilt whole motor:
# design, bytes, SHA-256. The archive holds all 1,000 designs.
MOTOR_TEST_DESIGNS = [
    (11, 1_923_388,
     "873797f2b271cb7b78d703dfdc91f15b1b90afb2447e0307ea25879a0487f167"),
    (34, 2_119_334,
     "0b32e5c36a9258b7d1304a5a7acf5a52a6f5a3f0c1d74a8735f9cda3ed761ae7"),
    (40, 1_882_917,
     "d9fd0443c99d3d4005b66b89067355a6705e3ccc603781262da445d946602328"),
    (71, 1_846_985,
     "df75d75cb7cb3dcd99c28d28a272817381d879c1442554f0ee250fa7b8d9bb99"),
    (82, 2_085_907,
     "f471685899fb465dd783e09e93e0923470336fb2972c407ade03d82c56e66fa1"),
    (83, 1_798_807,
     "d99ef041a26e1a3f23aa6b4853bf0e2050320bb8088fa44a0d98fb111b3f684a"),
    (87, 2_081_142,
     "e2a0fb9686c9a03bf4c49fbd97aa46ae7e2ef6e5d486361be824ae15ddcbf581"),
    (89, 1_582_229,
     "1fb698c4ee8a3a8e803c51628025b65e06b38dd7ebe2641bfa044b51e42f4551"),
    (137, 1_939_017,
     "a77650ab2511eff6ce5cef25ea01ce9a52106d8cecabf663ca408a436f7f2767"),
    (138, 1_798_021,
     "b1908b63a245400a40284f055135880e0ea7381e1797929d8683c38d44c4d417"),
    (142, 2_123_287,
     "7c2338f3a2b84d060c191877960521a220070590cf95799be8be55fa697e41fb"),
    (169, 2_091_078,
     "fb2ee3fc83f8c15f92a6370c95264a8904c9f543d97de8582a6a58fb11659364"),
    (193, 2_183_945,
     "059ff7cc8f73f41aefc2fceb9c921dabf3c3f8f0044082ae1ab112995abd9101"),
    (200, 1_951_309,
     "567ab3020dc22f72a2d6017bd40af4c940c61e4bcc621d501b4f5fb3563ae83b"),
    (210, 2_062_541,
     "bec961d0bb4391d3dd14e7dbae8be85a10ba824d99b33ed393d9b2ea16fa9ddc"),
    (211, 1_893_971,
     "ad79c0661e5ab899c1da1c1a16b9e48f475a9fe1658c6c518861fa5cc9bf8d8f"),
    (214, 2_023_278,
     "9e8b624866dc5387a2d99a370081345943a9703342dc9b23e9af55155cf57664"),
    (219, 2_048_383,
     "54783c818332078a580e4c26d41f562e07453c537ccaed9abf25c5c4e36a6523"),
    (228, 1_799_438,
     "46fbc47976518a795655f6bd54491c024f524fcfc8073b6d64dccfe8725938f7"),
    (236, 1_949_414,
     "23029493ffef95803a01cdc757f9b83ec640f55531643143421e4d8384021123"),
    (238, 1_980_429,
     "e7fe58a6c2652b402e9e7fdf910ee4f8a4b5bafefc2b3d565a48bb572eafaa5c"),
    (240, 1_499_713,
     "998a7fb3343d0c8be5f76808d83609f57f87c19f7de7ca6ccdfcd08a3c47a9a4"),
    (245, 1_469_646,
     "9685ca3b35a7fa54d439baef6032b2fe0affb79df8d9dbf69c9e348346d37249"),
    (276, 1_957_339,
     "490fd2b73374be785d86ee970ea2c1e44410c2dd1273270e32ec16e360852b81"),
    (278, 2_258_848,
     "6872aee46ef47b623a00f7f0e144d9839a72e67e783565caaa26c20918845dbf"),
    (281, 1_959_515,
     "e35343c753fbdfc7e4d2e047ce3ae611e380ecdae16102dafba8e5af9d298d6d"),
    (287, 1_923_255,
     "f006cac745de65150aabe2681e029f33c677cfe45a7491390e3f185facd12876"),
    (290, 1_962_422,
     "f05e1e911773f2881434e0e8666aab89a00569305f9fe68aa104e4ae245c0d85"),
    (295, 1_921_196,
     "14ddfae577b6ec590e6b8ff98b2f61515a5dfff31196c3df27e2e7b673d37b3a"),
    (297, 1_823_174,
     "6f73da77dc17aeb05cafabecbd514b8bd627a5a1093bf457a4cc992021e649c3"),
    (308, 2_052_321,
     "c17f41f2d9f7aa5bab051635af87af93747691157c7d1e75ff9284083e0a9927"),
    (313, 2_097_689,
     "64e1cf29eb52731d8a823e7c229a10f1f29c7f36835c73cf6806507db6675151"),
    (319, 2_080_615,
     "09765be656399bca985242c403d1c96bf046652d9f6138753c909d5e572f0b4f"),
    (320, 1_366_671,
     "c641b968cbfc3946a2cc5553cbe102a7049eb3e8377898618602e887754fa67b"),
    (332, 1_909_313,
     "6d6dd5c0d4b9b9b0955b9fba1f62dc2ba8c0ba44f3f0c3e7e8eb843aa27a2962"),
    (333, 1_930_242,
     "c166c9049a9e8edd34e7dda204a1cbc1236cd90af6e7bc222f82d8b8427c2199"),
    (334, 2_196_375,
     "65c5ad1fd0369c4c1a16ea40e4cd0d0b24c06c89712c0805384c4f5a11d09e7b"),
    (345, 2_065_722,
     "7c2456c3a69dc2dafd694a4f14091c85999742c09467b0f59eac99ab5ca53e67"),
    (347, 2_066_982,
     "60d0b8a105e0de84aa1d06c318713b61ea678b3dfb218196882bd030b3540bc9"),
    (352, 1_795_164,
     "0c73750d119844e9baf6940af035559df865add9ec9658e476784a90d0817742"),
    (356, 1_832_428,
     "72212bb95f6f8bd7cb5dfd4be329442c18c14e19a9dcff5f55e4260238540617"),
    (360, 2_017_772,
     "c3996df43019378013cf30a15df71b9d4a981bfdfe567e80a881f176ff029b06"),
    (364, 1_897_281,
     "e3eacc05669a1fd0a5a53797228373df3d55e5b1c7b2dbad0ed501d8c4ac2dba"),
    (372, 1_934_541,
     "38159b94cc0c605cb6668eb3a914bde3eafebe6fc87470d534558c96fa5e74d7"),
    (378, 1_854_250,
     "3b06bdf44b433c86f86d29c21ddcea1b3fcdc3aba488092ba6dd2cf28c90dfe2"),
    (383, 1_951_393,
     "4cef70b407e22ad10a17fedb8b513229f216733cf43dccec14a764e55a689e93"),
    (429, 1_902_208,
     "5caa29ce9f7f43760a447ed9356104283472aae3b59cfbf88a066dcf8cf93212"),
    (469, 2_043_160,
     "b5a76f9c58d576d547620b82689f1278f3ad604c30f3af2287499de4de50b450"),
    (482, 1_893_215,
     "928f0b3e950413c834f2fadd301213f507d41f5a515a2e174e57de268dd16fec"),
    (495, 1_931_999,
     "3c7b7f625ea4e4cac8d9dc8d4771525d0111cb312fd8f59c8990917114423c48"),
    (500, 1_980_160,
     "6391b96d22423865ac0f61114862a8231c9db1588581f3b305581d6cfd2354dc"),
    (514, 1_735_187,
     "0f34b3e080fcaed27acdfe9f9c8a3a622c4aa41ea805a666c58f0e75fe8db211"),
    (520, 1_695_880,
     "313e6b89771fcc6315e8f4923344877997e255c260f60277d08aabd4607dbf61"),
    (523, 1_998_858,
     "dda11382e5f9d4e90e36ba88ee4ba758cc8f31287f49cbf950ce2cd5584bd261"),
    (524, 1_978_565,
     "9d35e74bcdc5fdd772b8e5f18d6eb6e3d4318af01baa23e96e0580d53980a64f"),
    (535, 1_889_948,
     "944408f2db21cc8c126b0b3cfdb7df44f2b6431e0bfd6088cb225b5f123e4d7a"),
    (537, 1_773_515,
     "c79672dcdd689829faf67e3394140cd65f212706fd2c077b59f01cfeafafd412"),
    (545, 2_011_690,
     "882edd5419eccffd50a94a68a825db1a5f7a885176b89c19295d518bab4e6552"),
    (558, 1_911_628,
     "d04558959663f67b507898487ef9ddd473947d33a3af5e0452a6ef1f19887bd6"),
    (576, 1_823_611,
     "3ccac450d347f0f1d892574ecf8c9dcc82b8e53a1a704b7947a7d0406a831fb7"),
    (584, 2_086_931,
     "be68b23502fca624e26ae999e685c088fcb208fa6aa4d9f7db5b7bfa9f19377f"),
    (585, 1_883_298,
     "aa3f4cc0401598716c824d6b3c25e50ea33135fa91294cf74ba9d72fccbe4fa4"),
    (590, 1_596_486,
     "a6ecd4de321e34bdab46a8cc97a1d31d89582b6d986f8e1a932578e04c618f24"),
    (591, 2_091_890,
     "ffcc8fe72f81b6ab43c8e6bef1f3bcfe2a5973bfe361b44cce7ec4dadc6c11b8"),
    (618, 1_714_591,
     "01a10baea1a6ba07ca77e059aa71ffadb5f7f3607952045824f7062d4e204ed8"),
    (627, 2_153_796,
     "d80da5dfe17f3b870982d6b81d6ffc8d72d5c7087f56608f44d0ff14da092558"),
    (636, 1_765_500,
     "18a653d440197225e3e653bec79c67682358b10c95abe4eda914fcc43e5cec5f"),
    (651, 1_885_822,
     "892e557ef1fe81b6bb66a93d029897e550711147935b6a8a2a0f75783dbea432"),
    (653, 1_997_578,
     "fa6ce13398acfeb9526abc10f95b73814f8104fedbcec4983ee842d3ac08a65e"),
    (657, 1_877_256,
     "d47973d1f77d0ea9205305d075cc63e658b6a1a504bc93800291d7b44b1121ea"),
    (663, 1_732_447,
     "522291b538f324956620cf56e4472a53f4486d8069271e0fba4d15739ab06651"),
    (669, 1_945_164,
     "25f67c2589863ed447d4d1d45b68cffbffb87840cd85fda0598b9d4562672833"),
    (678, 1_773_263,
     "0033a5e041bca2e0b1cf0af34e8189a0c8c952ffcfdccd3947f045abb25feb99"),
    (679, 1_840_089,
     "9f3359486c32ec539af8322e5f7d79e07dc03f27e021e55fe88c46a651153236"),
    (698, 1_817_946,
     "69d16580aaa95f818846613faa1c5efd9e86077dd2a2723bf5f5b8041b894fcf"),
    (735, 2_003_051,
     "cbd256dbe8cb68b33c79903c611bb323f77c7c1f451b7c619de67cf7bfa4d504"),
    (742, 1_952_549,
     "0481f0502a3855267d77ad5b7c9af25cd0e436d61b1d0df149e12d91efa06511"),
    (798, 1_905_679,
     "0354285b56b29bc1808eae764929faf50fa64fe21b274dd1540a1e992450dc62"),
    (799, 1_831_833,
     "e7cb4536b960b8b5c1108a584ef2579ab86d409faee9a251d402be4c1c43696e"),
    (801, 1_972_986,
     "777ee32f07b0464fc55f166452f2f9782dca0d55619799b6940e6381f0a2b0c1"),
    (812, 1_906_085,
     "727a384a27471ec9897d880b7797d4729cdabfef30a77bc7d91e52ea91843b07"),
    (817, 1_807_328,
     "26992957fc2158467df1e59b3fef07e4db058cd32936ae38b5592f29b4106a2d"),
    (821, 1_742_938,
     "cdedb9bfe57f4736f4d57dae030ecdbd33d6f8ceb2ec195212b652c592c9aa2a"),
    (823, 1_774_457,
     "82f3a92bf41a7d6b9ded80a1c6e7822d9ed3b7452209de3c9765056579f444c4"),
    (824, 2_100_060,
     "25844f44aa1d013298f82e674127baed6f7b68c1d0fc145fd590e0afc8ab141d"),
    (866, 2_080_404,
     "e28910dffea95d617f55627d5215eb5692dafd64638ad1beb922e2782eb57274"),
    (884, 1_794_447,
     "adc0cc618c1a133d739e9b2c7ddf0014bb861105fcbcdc7e18ff9b367f393067"),
    (894, 1_856_283,
     "e876dd50685370664b7c2c9ed729f5313119c751e2486c5f2800b1ad004e842e"),
    (897, 1_861_077,
     "df8bae8a496622f9b5827003f1f0a246bb783b7bb87381ba8a2f562a632008f1"),
    (900, 1_900_938,
     "7e4049c5509f2080baf6a5e6b8bfc60fc3fde99b87270296e8b3df4d70b249f1"),
    (908, 1_824_994,
     "a4ff4f863245699ea0f856b4a8d94befa24e96b9919a2c9975c8a0175f9acd60"),
    (918, 1_954_446,
     "90a445b3077e1426c6eb3c590b94ff82b6263cc4ecaab676c8dff45370d7bc0e"),
    (925, 1_769_585,
     "a379bac529a5b3943bf83b663215b2478dfd077abeb7a350aaa282e14890fc99"),
    (942, 1_932_662,
     "2272e65f0dbe89465d1ced5dc4a03040cbd1c54e5f8b788541d506941fca9a8d"),
    (951, 2_006_091,
     "f272c0737d06c511b968bf8c91f2b9eb71af39d3fb0c66aab3c19e7d5c866877"),
    (964, 1_588_292,
     "ee90ac48ff07094c33b1e1c371ad37c1008079c0ac0f3cc8e29f4177c7a1c87e"),
    (978, 1_808_906,
     "180919e750afe6ed85133a7da816129a95d0f29748f8b4022a7ec7ccb5be2edb"),
    (990, 1_691_503,
     "4899bcdd7ddcc627da9c8ea133b32a2cb26c17cfdd6dea3f20adbd45bdfbf433"),
    (995, 1_901_684,
     "ba56d001908134cf07e6f61b0843f756a01cc0534f39012088b1bc75c79b1950"),
]

# Source, original path, installed path, bytes, SHA-256. A blank destination keeps the original path.
CHAPTERS = {
    1: [],
    2: [
        Asset("mirror", "jupyter_book/Chp2/content/dataset/coil_cnn_dataset.pkl",
              "C2_MagFieldPred/dataset/coil_cnn_dataset.pkl", 1_166_725_011,
              "2fbc5d8e32a3804b4629930c9beb2e5b1d3747be26db1186cda4ad2fcbd6df02"),
        Asset("transformer", "C2/dataset/transformer_grid_r512/B.npy",
              "C2_MagFieldPred/dataset/transformer_grid_r512/B.npy", 1_048_576_128,
              "498f53ec118747254a630cec5588622045f3c1f2189a787037a2e1498275313e"),
        Asset("transformer", "C2/dataset/transformer_grid_r512/F.npy",
              "C2_MagFieldPred/dataset/transformer_grid_r512/F.npy", 1_572_864_128,
              "ea2de7929760f92d6963f70dac38be025987b01a9ab3be59ac4c6ee0c6d45e94"),
        Asset("transformer", "C2/dataset/transformer_grid_r512/JF.npy",
              "C2_MagFieldPred/dataset/transformer_grid_r512/JF.npy", 1_048_576_128,
              "054a31a779eefdec06f2e122af884132111a908559e926fe6675d7bee1ee6b0a"),
        Asset("transformer", "C2/dataset/transformer_grid_r512/mask.npy",
              "C2_MagFieldPred/dataset/transformer_grid_r512/mask.npy", 262_144_128,
              "1dbbdb4f1a9fef6fe5de9396d3f94da575ea77d2349161de1586823fcac165d5"),
        Asset("transformer", "C2/dataset/transformer_grid_r512/samples.json",
              "C2_MagFieldPred/dataset/transformer_grid_r512/samples.json", 627_307,
              "7a7748d81e5697fddfc0548f94ca2965709c78768a54210febdbec53a6fbb402"),
        Asset("motor", "C2/dataset/motor24_pole_r256/B.npy",
              "C2_MagFieldPred/dataset/motor24_pole_r256/B.npy", 1_310_720_128,
              "2856293242cbb81370424b5c1bdf6616249fc37dcb41a3baecd70a6f12a44324"),
        Asset("motor", "C2/dataset/motor24_pole_r256/J.npy",
              "C2_MagFieldPred/dataset/motor24_pole_r256/J.npy", 1_310_720_128,
              "d54e111dc5b23c714284e6699bd951adb9faf49411ca9485edaf2dec2f94bc17"),
        Asset("motor", "C2/dataset/motor24_pole_r256/mask.npy",
              "C2_MagFieldPred/dataset/motor24_pole_r256/mask.npy", 327_680_128,
              "b98a34f22370abaf3caf3c9f863ca10222d4228ecc61b7cd920c8167782d62f7"),
        Asset("motor", "C2/dataset/motor24_pole_r256/samples.json",
              "C2_MagFieldPred/dataset/motor24_pole_r256/samples.json", 2_440_325,
              "1fbc117c38f9458cbe6b71a7ef21ef7cb500f11c8c1f84730c6a2a989bfaafef"),
        *[Asset("motorfem", f"C2/dataset/motor24_fields/design_{d:04d}.npz",
                f"C2_MagFieldPred/dataset/motor24_fields/design_{d:04d}.npz", n, sha)
          for d, n, sha in MOTOR_TEST_DESIGNS],
        Asset("mirror", "jupyter_book/Chp2/content/dataset/pinn/coil_n100/sample_0000.pkl",
              "C2_MagFieldPred/dataset/pinn/coil_n100/sample_0000.pkl", 4_742_059,
              "b0e529c078297d39c8a0578d20a771e21a48d4ee930976ff34e9e4146ba99c1f"),
        Asset("weights1", "runs/C2/2.4/2026-10-26_073508_baseline/weights/c_core_force_ann.pth",
              "C2_MagFieldPred/models/weights/c_core_force_ann.pth", 21_415,
              "a17ce02a1f7715536869819fd6ccfe31f7a063436a60560d249a13e6bc70370a"),
        Asset("results1", "runs/C2/2.6/2026-10-26_073509_baseline/files/cnn_dense_unet_history.json",
              "C2_MagFieldPred/models/files/cnn_dense_unet_history.json", 4_075,
              "154448c4dcc6d5e1c1297d7ece332d36a50392ca6bfc42cfd17dc16684156593"),
        Asset("results1", "runs/C2/2.6/2026-10-26_073509_baseline/files/cnn_dilated_unet_history.json",
              "C2_MagFieldPred/models/files/cnn_dilated_unet_history.json", 4_102,
              "c994021bb798841f9d05b3a24505d61799b52e8865663fc5b7b625580b6b286a"),
        Asset("results1", "runs/C2/2.6/2026-10-26_073509_baseline/files/coil_baseline_unet_04c_history.json",
              "C2_MagFieldPred/models/files/coil_baseline_unet_04c_history.json", 2_790,
              "d8f1d17df942121ad2c4cf6d1b08e5a86b69a31df9682c4207a480d3a153c144"),
        Asset("mirror", "jupyter_book/_runs/c2_full/kaggle_v2_redl/out/models/coil_baseline_unet_04c.pth",
              "C2_MagFieldPred/models/weights/baseline_unet.pth", 93_274_647,
              "35c4d1cd25bd41b5bf7a7db8e9da7b77ce59002a523f9d202a4f570157bdb61b"),
        Asset("mirror", "jupyter_book/Chp2/content/cnn_dense_unet.pth",
              "C2_MagFieldPred/models/weights/dense_unet.pth", 13_406_693,
              "f9d34f4503902dda86a2e6bb1b33dc0b82bfb91243931dae728ce83e50cee33f"),
        Asset("mirror", "jupyter_book/Chp2/content/cnn_dilated_unet.pth",
              "C2_MagFieldPred/models/weights/dilated_unet.pth", 13_406_781,
              "8a93e78ecca8a773137e2784bd7e5b668d484a045181d52b0bc195aa542dc31a"),
        Asset("results1", "runs/C2/2.7/2026-11-08_081325_rerun/files/mc_dense_unet_history.json",
              "C2_MagFieldPred/models/files/mc_dense_unet_history.json", 1_095,
              "7d64e4059732c0fbf8133a8f85eaf224f5d9189d22cfacd900e8a19ec29e4265"),
        Asset("results1", "runs/C2/2.7/2026-11-08_081325_rerun/files/mc_dilated_unet_history.json",
              "C2_MagFieldPred/models/files/mc_dilated_unet_history.json", 1_121,
              "2b58e5ba3861bf45b2b8441c9879ec207f398ff1c077e3f9f0f20efcaf431398"),
        Asset("weights1", "runs/C2/2.7/2026-11-08_081325_rerun/weights/mc_dense_unet.pth",
              "C2_MagFieldPred/models/weights/mc_dense_unet.pth", 13_406_713,
              "29a5b74800c7f739c8b4b46d85a682067673de456ac198cd8c6d68cb0b82a3b5"),
        Asset("weights1", "runs/C2/2.7/2026-11-08_081325_rerun/weights/mc_dilated_unet.pth",
              "C2_MagFieldPred/models/weights/mc_dilated_unet.pth", 13_406_801,
              "b491978797376812d4b01d5f2a2b035c970384a0ee38d0ec3f7e58b8fda647b9"),
        Asset("transformer", "runs/C2/2.6/2026-12-30_150405_transformer/files/transformer_unet_history.json",
              "C2_MagFieldPred/models/files/transformer_unet_history.json", 3_808,
              "c6ebe887391d94edf4ed71c42a8df90cbbcab551bbc303654630ac8c8aff5e8d"),
        Asset("transformer", "runs/C2/2.6/2026-12-30_150405_transformer/weights/transformer_unet.pth",
              "C2_MagFieldPred/models/weights/transformer_unet.pth", 13_409_149,
              "ad8854cc29a130095fb2cabe3b0f2bd057403d108bf34950989f991f4780b15a"),
        Asset("motor", "runs/C2/2.6/2026-12-30_141859_motor/files/mc_motor_unet_history.json",
              "C2_MagFieldPred/models/files/mc_motor_unet_history.json", 1_124,
              "1f965b93cebc4a3b0a3263fa22fbc71ded4fecafe868f490ddbd528f89206fe9"),
        Asset("motor", "runs/C2/2.6/2026-12-30_141859_motor/weights/mc_motor_unet.pth",
              "C2_MagFieldPred/models/weights/mc_motor_unet.pth", 13_409_017,
              "4b466313d03562587d063ea938122dd637568df52d73b17d888dd4803f118237"),
    ],
    3: [
        Asset("maps", "runs/C3/3.2/2026-12-28_131645_theory/files/phase1_samples.csv",
              "C3_PerfMapPred/dataset/phase1_samples.csv", 2_457,
              "5dbfded31f5a179ebc98f36dda49ae02d491f631c668a782228740256b68b578"),
        Asset("maps", "runs/C3/3.2/2026-12-28_131645_theory/files/phase2_trajectory.csv",
              "C3_PerfMapPred/dataset/phase2_trajectory.csv", 15_734,
              "df2c85bdac1de654aed5830af37ffa23fa6abc5124bfed6f1a357797156795d6"),
        Asset("maps", "runs/C3/3.2/2026-12-28_131645_theory/files/phase3_eta_points.csv",
              "C3_PerfMapPred/dataset/phase3_eta_points.csv", 14_174,
              "46ec79c74916c3f4d072c17f6f68ead475d3a93855cd089eb38e3470c6391949"),
        Asset("maps", "runs/C3/3.3/2026-12-28_131645_data_and_analysis/files/ipm24.fem",
              "C3_PerfMapPred/dataset/ipm24.fem", 23_027,
              "bb6859e1df7438eba314ee887ac5f65b222b62557c667248ee55ab2a76f47518"),
        Asset("maps", "runs/C3/3.3/2026-12-28_131645_data_and_analysis/files/fscw12.fem",
              "C3_PerfMapPred/dataset/fscw12.fem", 17_574,
              "114eac16dc6585f2f65653a2ae1272795eec7932e1a1514776c9279b8774c990"),
        Asset("maps", "runs/C3/3.3/2026-12-28_131645_data_and_analysis/files/torque_vs_position.csv",
              "C3_PerfMapPred/dataset/torque_vs_position.csv", 933,
              "d57e25d58e3da9c1082b246fcd12cb514a196a9eb6ffc02233bee8a1b5e243f7"),
        Asset("maps", "runs/C3/3.3/2026-12-28_131645_data_and_analysis/files/phase3_points.csv",
              "C3_PerfMapPred/dataset/phase3_points.csv", 14_789,
              "b0076f1bbd1542d0db2d38912f6990ab6d95e607608e7ff7c27f4a6602e1b113"),
        Asset("maps", "runs/C3/3.3/2026-12-28_131645_data_and_analysis/files/reference_maps.npz",
              "C3_PerfMapPred/dataset/reference_maps.npz", 188_585,
              "63e9b89336480b1be7ab2d40de9e4e5ead5fef3c0f4eca2c21faaa4065e20f19"),
        Asset("maps", "runs/C3/3.3/2026-12-28_131645_data_and_analysis/files/design_table.csv",
              "C3_PerfMapPred/dataset/design_table.csv", 3_182_743,
              "4b8dca38cde4bcd97ba3a676b9673f5c85604210736157e3f9c9467db78c5d70"),
        Asset("maps", "runs/C3/3.3/2026-12-28_131645_data_and_analysis/files/ipm/designs.npz",
              "C3_PerfMapPred/dataset/ipm/designs.npz", 42_533_331,
              "95303f82595017fa51c882125ea3e1119a3b7c7d9b3e26620945a0b054210675"),
        Asset("maps", "runs/C3/3.3/2026-12-28_131645_data_and_analysis/files/fscw/designs.npz",
              "C3_PerfMapPred/dataset/fscw/designs.npz", 46_777_502,
              "12d77a99593eb2cd97a52129708a07bc14301c93b21f192ac42d4776d7795d92"),
        Asset("maps", "runs/C3/3.3/2026-12-28_131645_data_and_analysis/files/three_ipm_designs.npz",
              "C3_PerfMapPred/dataset/three_ipm_designs.npz", 106_173,
              "5cbe679f9076cdd22f01d4b37fa59b7d7219d9d858de0a7072f05bc82dfb5ebc"),
        Asset("maps", "runs/C3/3.4/2026-12-28_131648_networks/files/hist.npz",
              "C3_PerfMapPred/dataset/hist.npz", 672_568,
              "8022749ece94cd749e011e510847131dadef4c33c2f2ebe02f0b9b5d613065ef"),
        Asset("maps", "runs/C3/3.4/2026-12-28_131648_networks/files/predictions.npz",
              "C3_PerfMapPred/dataset/predictions.npz", 74_802_549,
              "548a2ae7d98e7d622e8c0e1854fa1935b331c8d4b860c22f90329c1d3eabcd0f"),
        Asset("maps", "runs/C3/3.5/2026-12-28_131649_transfer/files/scores.csv",
              "C3_PerfMapPred/dataset/scores.csv", 129_340,
              "2d06441cacd783fb945879e9ea268e1f725c16e8a0a301682c41dc19cc83ea56"),
        Asset("maps", "runs/C3/3.5/2026-12-28_131649_transfer/files/per_design.npz",
              "C3_PerfMapPred/dataset/per_design.npz", 1_944_351,
              "9276380a24dab4a24711b191c1a417259023f09432ae5d32d583638114cbe20b"),
        Asset("maps", "runs/C3/3.6/2026-12-28_131651_results/files/learning_curves.csv",
              "C3_PerfMapPred/dataset/learning_curves.csv", 13_067,
              "3e4f1f6cb992ebb12ddd615939b8bdc6bcb6813d5c57cf7aa1c36645eba76e0b"),
    ],
    # Byte-identical (SHA-256) to these stored records of the private book repository:
    #   C4_SeqTO/dataset/ga/ga_best_mask.npy <- runs/C4/4.6/2026-11-05_090758_ga_coilfix_running/files/ga/ga_best_mask.npy
    #   C4_SeqTO/dataset/ga/ga_logbook.json <- runs/C4/4.6/2026-11-05_090758_ga_coilfix_running/files/ga/ga_logbook.json
    #   C4_SeqTO/dataset/synrm_ga/ga_best_mask.npy <- runs/C4/4.6/2026-11-05_090758_ga_coilfix_running/files/synrm_ga/ga_best_mask.npy
    #   C4_SeqTO/dataset/synrm_ga/ga_logbook.json <- runs/C4/4.6/2026-11-05_090758_ga_coilfix_running/files/synrm_ga/ga_logbook.json
    #   C4_SeqTO/dataset/q_improved/training_stats_improved.json <- runs/C4/4.6/2026-11-02_093114_ql_ccore_coilfix/files/training_stats_improved.json
    #   C4_SeqTO/dataset/ql_check/replay_and_check.json <- runs/C4/4.6/2026-11-07_072050_ql_ccore_check_solves/files/replay_and_check.json
    #   C4_SeqTO/dataset/ql_check/greedy_mask.npy <- runs/C4/4.6/2026-11-07_072050_ql_ccore_check_solves/files/greedy_mask.npy
    #   C4_SeqTO/dataset/ql_check/ep_009_mask.npy <- runs/C4/4.6/2026-11-07_072050_ql_ccore_check_solves/files/ep_009_mask.npy
    #   C4_SeqTO/dataset/q_synrm_5x5/training_stats_improved.json <- runs/C4/4.6/2026-11-07_080428_ql_synrm_5x5_running/files/ql_synrm/training_stats_improved.json
    #   C4_SeqTO/dataset/q_synrm_5x5/ep_012_mask.npy <- runs/C4/4.6/2026-11-07_080428_ql_synrm_5x5_running/files/ql_synrm/episodes/ep_012_mask.npy
    #   C4_SeqTO/dataset/ql_synrm_check/scores.json <- runs/C4/4.6/2026-11-07_081455_ql_synrm_check_solves/files/scores.json
    4: [
        Asset("data", "C4_SeqTO/dataset/ga/ga_best_mask.npy", "", 5_168,
              "d789b703a22c31b4f34e0a7caa55f9ddfc50ecb875b1aba74add6a1a95c4fc85"),
        Asset("data", "C4_SeqTO/dataset/ga/ga_logbook.json", "", 5_065,
              "bccd96d6ec1ad764d47ee422a4b3d076d0330b1f27d989fd1e8bd2da5806c842"),
        Asset("data", "C4_SeqTO/dataset/synrm_ga/ga_best_mask.npy", "", 328,
              "5df6c8b7c055d72310a212393d76aff28fdfc08345f2017aa1c5ba7301bcb7fc"),
        Asset("data", "C4_SeqTO/dataset/synrm_ga/ga_logbook.json", "", 3_288,
              "07a5465e898b83d890b24295433c2558f3dd7b1bd0549a2e3c531df7514a438d"),
        Asset("data", "C4_SeqTO/dataset/q_improved/training_stats_improved.json", "", 10_121,
              "f72ad6b351a5b797d949177d1b4288d6c77eec39d4fe8537b3215bf8835fba5e"),
        Asset("data", "C4_SeqTO/dataset/ql_check/replay_and_check.json", "", 5_120,
              "c97594c186209f55428d96eaf56a9abc8a720a41b7a17c3f0ca07a4f8624b522"),
        Asset("data", "C4_SeqTO/dataset/ql_check/greedy_mask.npy", "", 5_168,
              "553f0c3e73371bf8fd5b8ded70fc1c1b75d28afabf79f1a89763dd5783336a03"),
        Asset("data", "C4_SeqTO/dataset/ql_check/ep_009_mask.npy", "", 5_168,
              "109c727e40edde0065645a4ce48a23a97bf4d85db0185e8fac76b156a766733c"),
        Asset("data", "C4_SeqTO/dataset/q_synrm_5x5/training_stats_improved.json", "", 3_124,
              "0370a6f058ac4b21df17f7e33b33218bdb03b5de68121e211352ee5efd08ca6d"),
        Asset("data", "C4_SeqTO/dataset/q_synrm_5x5/ep_012_mask.npy", "", 328,
              "211f96d4656f40ad421efdb4284b455fa0d6a72717b8cc1a997b3ced5cca5760"),
        Asset("data", "C4_SeqTO/dataset/ql_synrm_check/scores.json", "", 30_167,
              "e522cccbb92fc15fae694418e576da6ea06419fc12c7df59e26b255101b302d2"),
    ],
    5: [
        Asset("results2", "runs/C5/5.4/2026-11-14_014726_dqn_movesA/files/best_mask.npy",
              "", 2_648,
              "5ed1aab2383d64d7aadf2fa58acd65363de37c100f281888b6e922843cc7f920"),
        Asset("results2", "runs/C5/5.4/2026-11-14_014726_dqn_movesA/files/training_stats.json",
              "", 47_260,
              "35450318c4e9b6634913f79de8e46453f508d3e541076cc1142659cef8d25e8c"),
        Asset("weights2", "runs/C5/5.4/2026-11-14_014726_dqn_movesA/weights/checkpoint.pt",
              "", 36_264_352,
              "d201e403667e1c1d4e9320ee99f645283bcce04a8b01b448de3873bc2c078301"),
    ],
}
# The Chapter 5 comparison also reads the Chapter 4 GA design (installed with Chapter 4 under C4_SeqTO/dataset/).
CHAPTERS[5].extend(a for a in CHAPTERS[4] if a.path == "C4_SeqTO/dataset/ga/ga_best_mask.npy")


def size(n):
    for unit in ("B", "kB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.2f} {unit}" if unit != "B" else f"{n} B"
        n /= 1000


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def target(asset):
    p = ROOT / asset.local
    if p.is_symlink() or p.resolve() != p or not p.is_relative_to(ROOT):
        raise ValueError(f"Unsafe destination {p}")
    return p


def matches(p, length, sha):
    return p.is_file() and p.stat().st_size == length and digest(p) == sha


def plan(assets):
    """Group missing assets by remote object, even across chapters."""
    pending = {}
    for a in assets:
        p = target(a)
        if p.exists():
            if not matches(p, a.size, a.sha256):
                raise ValueError(f"{a.local} differs from the book copy. Move it aside before retrying.")
        else:
            pending.setdefault(a.transfer, []).append(a)
    return pending


def show(label, assets, pending):
    missing = [a for a in assets if a in pending.get(a.transfer, ())]
    downloads = {a.transfer for a in missing}
    total = sum(a.size for a in assets)
    n = len(missing)
    print(f"{label:<8} {len(assets):>5} {size(total):>12} {n:>9} {len(downloads):>10} "
          f"{size(sum(t[3] for t in downloads)):>12}")


def check_remote(transfers):
    """HEAD only. Check the pinned revision and size before any data transfer."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    failures = []
    for repo, revision, filename, length, sha in transfers:
        url = hf_hub_url(repo, filename, repo_type="dataset", revision=revision)
        try:
            meta = get_hf_file_metadata(url, timeout=30)
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            failures.append(f"{repo}/{filename} ({status or type(exc).__name__})")
            continue
        if (meta.size != length or meta.commit_hash != revision or
                (meta.etag and len(meta.etag) == 64 and meta.etag != sha)):
            failures.append(f"{repo}/{filename} (revision, size or checksum mismatch)")
    if failures:
        raise ValueError("Hugging Face check failed for\n  " + "\n  ".join(failures) +
                         "\nFor 401/403, run 'uvx --from huggingface_hub hf auth login' "
                         "with read access to the listed datasets.")
    print(f"Verified metadata for {len(transfers)} Hugging Face objects.")


def extract(archive, wanted, stage):
    """Stream only allowlisted regular files. Never extract archive paths or links."""
    import zstandard
    remaining = {a.path: a for a in wanted}
    with archive.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as stream:
        with tarfile.open(fileobj=stream, mode="r|") as tar:
            for member in tar:
                a = remaining.pop(member.name.removeprefix("./"), None)
                if a is None:
                    continue
                if not member.isfile() or member.size != a.size:
                    raise ValueError(f"Invalid archive member {member.name}")
                out = stage / a.local
                out.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, out.open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                if not matches(out, a.size, a.sha256):
                    raise ValueError(f"Checksum mismatch for {a.path}")
                if not remaining:
                    break
    if remaining:
        raise ValueError("Missing archive members: " + ", ".join(remaining))


def install(pending):
    from huggingface_hub import hf_hub_download
    # Verify one transfer at a time. Reruns skip the groups already installed.
    for i, (transfer, wanted) in enumerate(pending.items(), 1):
        repo, revision, filename, length, sha = transfer
        print(f"[{i}/{len(pending)}] {filename} ({size(length)})", flush=True)
        with TemporaryDirectory(prefix=".book-download-", dir=ROOT) as name:
            stage = Path(name)
            with TemporaryDirectory(dir=stage) as tmp:
                try:
                    src = Path(hf_hub_download(repo, filename, revision=revision,
                                               repo_type="dataset", local_dir=tmp))
                except Exception as exc:
                    raise ValueError(f"Download failed for {filename} ({type(exc).__name__}). "
                                     "Retry to resume from the last verified group.") from None
                if not matches(src, length, sha):
                    raise ValueError(f"Checksum or size mismatch for {filename}")
                if wanted[0].source in FILES:
                    for a in wanted:
                        out = stage / a.local
                        out.parent.mkdir(parents=True, exist_ok=True)
                        os.link(src, out)
                else:
                    extract(src, wanted, stage)
            for a in wanted:
                dest = target(a)
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.link(stage / a.local, dest)
    print(f"Installed and verified {sum(map(len, pending.values()))} files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chapter", "-c", default="all", choices=["all", *map(str, CHAPTERS)],
                        type=lambda s: s.lower().removeprefix("c"), help="Chapter number or all (default)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--query", action="store_true", help="Show sizes without connecting (default)")
    mode.add_argument("--check", action="store_true", help="Check pinned remote metadata without downloading")
    mode.add_argument("--download", action="store_true", help="Fetch and verify only missing book files")
    parser.add_argument("--list", action="store_true", help="Include the individual local paths and sizes")
    args = parser.parse_args()
    chapters = list(CHAPTERS) if args.chapter == "all" else [int(args.chapter)]
    assets = list(dict.fromkeys(a for ch in chapters for a in CHAPTERS[ch]))
    if len({a.local for a in assets}) != len(assets):
        raise ValueError("Conflicting entries in the download catalog")
    pending = plan(assets)
    print("Chapter  Files    Installed   Missing    Objects     Transfer")
    for ch in chapters:
        show(f"C{ch}", CHAPTERS[ch], pending)
    if len(chapters) > 1:
        show("Unique", assets, pending)
    print(f"{len(assets)} files, {sum(a.size for a in assets):,} bytes after installation. "
          f"{len(pending)} remote objects, {sum(t[3] for t in pending):,} bytes to fetch.")
    if args.list:
        for a in assets:
            state = "missing" if a in pending.get(a.transfer, ()) else "verified"
            print(f"  {state:8} {a.size:>14,}  {a.local}")
    if args.check and assets:
        check_remote(dict.fromkeys(a.transfer for a in assets))
    elif args.download:
        if not pending:
            print("No downloads needed.")
            return
        check_remote(pending)
        install(pending)


if __name__ == "__main__":
    try:
        main()
    except ImportError as exc:
        raise SystemExit(f"{exc}. Use 'uv run scripts/download.py' for network commands.") from None
    except (ValueError, OSError, tarfile.TarError) as exc:
        raise SystemExit(str(exc)) from None
