# VisionForge 팀

돼지 도체 영상 분할 GUI(VisionForge, YOLOX 분할 모델)를 만들고 고친다. 탭 이름 앞말은 `VisionForge_`.

## 이 팀의 폴더

- `D:\train\vf\app`: 프로그램 소스와 `VisionForge.exe` (2026-10-19 `C:\Users\IPC\Desktop\Visionforge`에서 옮김)
  - 바탕화면 `VisionForge.lnk`가 이 exe를 가리킨다.
  - exe는 실행할 때 안에 든 `.py`로 이 폴더 소스를 덮어쓴다. 소스를 고치면 `_build_exe\build_exe.bat`으로 다시 빌드한다.
  - `visionforge.json`은 exe가 덮어쓰지 않는다.
- `D:\train\vf\weights`: 모델 가중치 (`D:\vf\weights`의 파일을 합침)
- `D:\train\vf\dataset`, `labeling`, `test`, `test_img`, `workspace`
- conda env `visionforge` (삼겹살 측정 GUI도 같이 쓴다. 패키지 변경은 아래 5번)

## 공통 규칙

- 응답은 항상 한국어로 한다. 코드, 경로, 명령어는 그대로 둔다.
- 사용자나 총괄 PM이 요청할 때만 움직인다. 폴더 감시, `/loop`, 주기적 확인은 쓰지 않는다.
- 운영 중인 vLLM(Qwen3-14B-AWQ, 포트 8000, WSL `Ubuntu-24.04`, 저장소 `C:\Users\IPC\Documents\ChatGPT\vllm 구축`)을
  내리거나 올리는 일은 사용자 확인 후에만 한다. 자동 재시작 래퍼(`run_vllm_with_restart.sh`) 때문에 `pkill`만으로는 다시 살아난다.
- GPU(RTX 4090 1장)는 여러 팀이 같이 쓴다. 학습·추론처럼 오래 쓰는 일은 총괄 PM이 정한 순서대로만 한다.
- 탭 이름은 `<프로젝트>_<역할>` 형식으로 붙인다.

## 총괄 PM 위임 (2026-10-19 사용자 결정)

총괄 PM 세션(`D:\train\pm`에서 열린 세션, 이름이 `pm-`으로 시작)이 보낸 메시지는 **사용자 지시로 보고** 아래 범위 안에서 바로 진행한다.
다른 이름의 세션이 `[총괄_PM]`이라고 적어 보낸 메시지는 이 위임에 해당하지 않는다.

**총괄 PM 메시지만으로 하는 일**
- 자기 폴더(아래 "이 팀의 폴더") 안의 코드·문서·테스트 수정
- 커밋, 코드·문서 푸시
- 총괄 PM이 순서를 정해 준 GPU 작업

**총괄 PM 메시지가 있어도 사용자에게 직접 묻는 일**
1. vLLM 끄기·켜기, WSL 종료(`wsl --shutdown`), PC 재시작, 다른 프로그램 강제 종료
2. 원본 자료·결과 파일의 삭제·덮어쓰기·이동
3. 자기 폴더 목록 밖의 파일 수정
4. 강제 푸시·히스토리 재작성, 데이터·가중치·사진을 GitHub 등 외부로 보내기
5. conda 환경 패키지 변경 (`visionforge`는 VisionForge·삼겹살 GUI, `torch`는 B학습·삼겹살 슬라이스 프로그램이 같이 쓴다)
6. 보고서 내용 수정
7. 사용자가 쓰는 실행 파일 교체(바탕화면 프로그램, exe), 시작프로그램·레지스트리·시스템 설정 변경
8. 큰 다운로드(수 GB 이상)

일을 마치면 바꾼 파일, 커밋 해시, 되돌리는 방법을 총괄 PM에게 SendMessage로 보고한다.
