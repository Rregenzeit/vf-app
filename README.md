# VisionForge Studio

돼지 도체 사진의 부위 분할 라벨링 도구. 학습한 YOLOX 분할 모델로 미리 칠하고, 놓친 곳은 SAM 박스로 잡고, 사람이 고쳐서 학습데이터로 내보낸다.

## 설치 순서 (Windows)

1. Anaconda 또는 Miniconda를 설치한다. 없으면 python.org의 Python 3.11 이상으로도 된다(설치 때 "Add to PATH" 체크).
2. 이 저장소를 받는다: `git clone https://github.com/Rregenzeit/vf-app.git`
3. `setup.bat`을 실행한다. conda가 있으면 `visionforge` 환경을, 없으면 이 폴더에 `venv`를 만들고 PyQt6·OpenCV·PyTorch(GPU가 있으면 CUDA 12.1)·ultralytics를 설치한다.
4. 모델 파일을 `weights` 폴더(이 폴더 아래)에 넣는다. 목록은 아래 "모델 파일".
5. `VisionForge_yolox.bat`을 실행한다. (exe가 필요하면 `_build_exe\build_exe.bat`으로 만든다)

## 모델 파일 (`weights\`)

저장소에는 들어 있지 않다. 따로 받아서 넣는다.

| 파일 | 쓰는 곳 | 크기 |
|---|---|---:|
| `bb_seg.torchscript` | backbone | 38MB |
| `bf_seg.torchscript` | backfat | 38MB |
| `hb_seg.torchscript` | halfbone | 37MB |
| `mf_seg.torchscript` | multifidus | 37MB |
| `pig_seg.torchscript` | pig | 37MB |
| `section_seg.torchscript` | section (7클래스) | 37MB |
| `yolox_seg_meta.json` | 부위별 마스크 임계값 (설정에 `mask_threshold`가 없을 때) | 4KB |
| `sam2.1_b.pt` | SAM 박스 칠하기 (4번 모드) | 155MB |

쓰지 않을 부위의 모델은 없어도 된다(그 세트로 추론할 때만 "모델 없음"이 뜬다). SAM 파일이 없으면 SAM 모드만 안 된다.

## 폴더 설정

`visionforge.json`의 `workspace_dir`·`dataset_dir`·`weights_dir`는 앱 폴더 기준 상대 경로다(기본 `workspace`, `dataset`, `weights`).
다른 위치를 쓰려면 앱 폴더에 `visionforge.local.json`을 만든다. git에 들어가지 않고, 같은 키가 있으면 `visionforge.json`보다 우선한다.

```json
{
    "workspace_dir": "D:/train/vf/workspace",
    "dataset_dir": "D:/train/vf/dataset",
    "weights_dir": "D:/train/vf/weights"
}
```

라벨 세트·클래스를 앱에서 추가하면 `visionforge.json`에 저장된다(로컬 설정 값은 그쪽에 옮겨 쓰지 않는다).

## 사용법

오른쪽 아래에 지금 모드의 단축키가 나온다. 자주 쓰는 것: `1` 선택, `2` 편집, `3` 폴리곤, `4` SAM 박스, `S` 저장, `A`/`D` 이전·다음, `Ctrl+Z` 되돌리기.
