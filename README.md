# scope-digest (SCOPE Weekly)
연구주제 기반 주간 논문 리포트. 결과는 `docs/`의 HTML/TXT로 생성되고 GitHub Pages로 읽습니다. 메일·비밀번호 불필요.

## 구조
수집(OpenAlex → 막히면 Crossref, arXiv는 ML 방법론만) → 키워드 일치로 분야 분류 → 아웃라이어(분야 밖) 논문 선정 → 급상승 표현·교차 갭 집계 → (선택) Gemini가 서술형 리포트 작성 → docs/ 저장

- ML 방법론 분야: 저널 제한 없음 (+ arXiv 프리프린트)
- 그 외 분야: `config.yaml`의 `journals`(SCIE 저널 ISSN 10개씩)로 한정

## 설정 (1회)
1. Settings → Actions → General → Workflow permissions → Read and write
2. Settings → Secrets and variables → Actions → New repository secret
   - `KHU_API_KEY` : ChatKHU 로그인 → 좌측 하단 API Gateway → API 키 생성 (선택. 호출 크레딧은 본인 계정에서 차감)
   - `GEMINI_API_KEY` : aistudio.google.com/apikey 에서 무료 발급 (서술형 리포트에 필요)
   - `OPENALEX_API_KEY` : openalex.org/settings/api 에서 무료 발급 (수집 안정화)
3. Actions → weekly-digest → Run workflow (요일 무관, 즉시 실행)
4. 첫 실행 후 Settings → Pages → Branch main, 폴더 /docs
스케줄: 매주 목요일 08:00 KST

## 조정 (config.yaml)
- `topics.*.keywords` : 분야별 검색어. `topics.*.journals` : 저널(ISSN). 저널 목록은 직접 고른 것이며 JCR 순위가 아님.
- `window_days`, `min_score`(잡음이 많으면 3), `max_papers_per_topic`
- `llm.models` : 시도할 Gemini 모델 순서

로컬 실행: `pip install -r requirements.txt && python digest.py` (`--dry-run` 이면 preview.html만 생성)

## LLM 순서
`config.yaml`의 `llm.providers`(기본 khu → gemini). KHU 키가 없거나 실패(크레딧 소진 등)하면 Gemini로, 둘 다 안 되면 알고리즘 모드로 발행합니다.
실패 원인은 페이지 상단 안내에 표시됩니다(키 값은 표시되지 않음). ChatKHU 모델은 `llm.khu_models`에서 바꿉니다.
실행 로그의 `khu 크레딧(호출 전/후)` 줄로 1회 사용량을 가늠할 수 있습니다(잔액 조회가 지원될 때).

## 영문판 (v2)
한글 리포트를 만든 뒤 같은 LLM 순서(khu → gemini)로 영어로 번역해 `YYYY-MM-DD-en.html`, `index-en.html`로 발행합니다(호출 1회 추가). 끄려면 `llm.english: false`. 번역이 실패하면 영문판은 알고리즘 집계 페이지로 나오고 원인이 상단에 표시됩니다.

## 암호 보호 (v2)
- 모든 페이지(최신호, 지난 호, txt판, 아카이브)를 AES-256-GCM으로 암호화하고, 브라우저에서 암호를 입력하면 열립니다(PBKDF2-SHA256 60만 회). 탭을 닫기 전까지 같은 탭에서는 다시 묻지 않습니다.
- Secret `PAGE_PASSWORD`(12자 이상) 등록 필수. 없으면 평문 발행을 막기 위해 실행이 중단됩니다. `encrypt: false`로 끌 수 있습니다.
- 첫 실행 때 기존 평문 문서는 자동으로 암호화되고 `.txt`·`docs/archive.json`은 삭제됩니다(`.txt`는 `-txt.html`로 대체, 아카이브 메타는 `data/archive.json`).
- 한계: 암호화 파일은 누구나 내려받아 오프라인으로 암호를 대입할 수 있습니다. 무작위 단어 4개 이상(또는 16자 이상) 암호를 쓰세요.
- 중요: Git 기록에 이전 평문이 남아 있습니다. 저장소가 public이면 기록(history)을 지우거나 저장소를 새로 만드세요.
- HTTPS(GitHub Pages)에서만 복호화가 동작합니다(file:// 로컬 열기는 브라우저에 따라 실패).

## v6 변경
- **한글 서술**: 프롬프트를 다시 썼습니다(번역투 금지 목록, 용어 표기표, 고쳐 쓰는 예시, 분야별 4문단 14-18문장, 연구 제안에 `연구 설계`·`성공 기준` 추가). 초안 뒤에 교정 호출을 한 번 더 합니다(`llm.polish`). 교정본이 구조·인용 번호·분량을 지키지 못하면 초안을 씁니다. `llm.tone: polite`면 ~합니다 체입니다.
- **중복 제외**: 이전 호에 실린 논문(DOI, arXiv 번호, 제목이 같은 것)은 다음 호에서 뺍니다. 기록은 `data/seen.json`(공개되지 않는 폴더)입니다. 같은 날짜 재실행은 영향이 없습니다. 최초 1회는 이미 발행된 암호화 txt 문서에서 기록을 복원합니다. 끄려면 `dedupe_history: false`.
- **암호 교체**: Secret `OLD_PAGE_PASSWORD`에 직전 암호를 넣고 `PAGE_PASSWORD`를 새 암호로 바꾼 뒤 실행하면 `docs/`의 기존 페이지가 모두 새 암호로 다시 암호화됩니다. 성공하면 `data/pwcheck.json`에 지문이 저장되어 다음 주부터는 점검을 건너뜁니다. 성공 후 `OLD_PAGE_PASSWORD`는 지우세요.
- **양자 분야**: `Quantum Algorithms & NISQ`(신규)와 `Quantum Computing for Practical Applications`(응용으로 재정의) 두 분야로 나누고, 둘 다 arXiv `quant-ph`를 함께 검색합니다(`preprint.extra`).

## v7 변경: 분야 밖 논문을 엮는 아웃라이어 추천
추천 주제가 이미 하는 연구 안에서만 맴돌던 문제를 줄이려고 세 가지를 바꿨습니다.
- **장비 분야 추가**: `Thin-Film Photonics & Sputtering`(스퍼터 박막·상변화·투명전극·광학 코팅)과 `Ultrafast Laser Processing`(펨토초 레이저 가공·초고속 광학) 두 분야를 저널 목록과 함께 넣었습니다.
- **아웃라이어 논문**: `horizon` 설정의 대표 저널(Nature, Science, Science Advances, Nature 자매지, Light, Advanced Materials)에서 넓은 검색어(박막, 레이저, 웨어러블, 바이오센서, 6G, LiDAR 등)로 후보를 모읍니다. 그중 (1) 우리 키워드 분야에 걸리지 않고 (2) 초록에 연구실 장비·역량(`lab.capabilities`) 표현이 있으며 (3) 이번 호 우리 분야 논문들과 어휘가 먼 순으로 최대 10편을 `Outlier Horizons` 분야로 싣습니다. 각 논문에는 이어지는 장비 이름이 붙습니다(초록 표현 기준이며, 그 장비를 썼다는 뜻은 아님).
- **제안 규칙**: 양자 제안 의무를 없애고 `proposals` 설정대로 씁니다. 기본값은 5개 중 아웃라이어 2개 이상, 연구실 장비로 시료를 만들고 측정하는 실험 제안 3개 이상, 시뮬레이션·양자 계산만으로 끝나는 제안 1개 이하입니다. 제안마다 `장비` 줄과 `아웃라이어` 표시가 붙습니다.
- 교차 갭 집계의 조합을 `gaps.mine`, `gaps.ext`로 옮기고 펨토초 레이저, 스퍼터, 웨어러블, 6G 같은 항목을 더했습니다.
- 분야가 8개로 늘어 `llm.papers_per_topic`을 10에서 8로 줄였습니다. OpenAlex 호출은 주당 약 160회에서 약 280회로 늘어납니다.
- 끄려면 `horizon.enabled: false`. 장비가 바뀌면 `lab.capabilities`만 고치면 됩니다.

## v8 변경: 추천 주제를 이론·실험 두 갈래로
- 연구 제안을 4개로 냅니다. 시뮬레이션·이론만으로 논문 출판이 가능한 주제(`proposals.theory`) 2개, 반드시 실험으로 검증해야 하는 주제(`proposals.experiment`) 2개입니다. v7의 "5개 중 아웃라이어 2개 이상, 실험 3개 이상" 규칙은 없앴습니다.
- 각 갈래에서 1개(`core`)는 기존 연구주제 안에서, 1개(`outlier`)는 기존 연구분야와 분야 밖 논문(Outlier Horizons)을 엮어서 냅니다. 그 주에 분야 밖 논문이 없으면 outlier 주제는 서로 다른 기존 분야 둘을 엮습니다.
- 제안마다 `이론·시뮬레이션` 또는 `실험 검증` 표시와, 해당하면 `아웃라이어` 표시가 붙습니다.

## v9 변경: 추천 주제의 신규성 점검
- 추천 주제마다 `선행연구`(가장 가까운 기존 연구), `새로운 점`(선행연구 대비 다른 점), `중요성·난점`(응용문제가 왜 중요하고 기존 방법으로 왜 쉽게 안 풀리는지)을 씁니다.
- 기존 방법을 새 대상에 그대로 적용한 주제는 신규성이 없는 것으로 보고 내지 않습니다. 새로움 점수(★) 기준을 정해 3점 이상만 냅니다.
- 이론 2·실험 2(각 기존 분야 1·아웃라이어 1) 구성은 그대로입니다.
- 선행연구 확인은 그 주 초록과 AI의 일반 지식 기준입니다. 실제 문헌 검색으로 확인하는 일은 초기 연구 단계에서 합니다.

