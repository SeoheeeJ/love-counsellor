
import html as _html
import json
import os
import sys
import re as _re
import threading
import time

import gradio as gr

IN_COLAB = "google.colab" in sys.modules
MODEL = os.getenv("MEDIATOR_MODEL", "gpt-5.6-luna")  # 쓰고 싶은 OpenAI 모델명으로 바꾸세요 (노트북의 모델 설정 셀에서도 바꿀 수 있어요)
CONFIRM_SECONDS = 25  # 요약 확인을 기다리는 시간 (지나면 자동으로 다음 사람에게 넘어감)
MAX_QUESTIONS = 4  # 진행자가 던지는 질문의 최대 횟수. 넘으면 질문을 멈추고 해결 제안으로 넘어감
SHORT_ANSWER_LEN = 20  # 이 글자 수 이하의 짧은 답만 '내용 있는 답인지' 먼저 확인 (그 외는 기존 경로 그대로)


# ───────────────────────── OpenAI ─────────────────────────
def _get_key():
    k = os.getenv("OPENAI_API_KEY")
    if k:
        return k
    try:
        from google.colab import userdata

        for name in ("OPENAI_API_KEY", "OPENAI_KEY", "OPENAI", "openai"):
            try:
                v = userdata.get(name)
                if v:
                    return v
            except Exception:
                continue
    except Exception:
        pass
    return None


_client = None
LLM_ERR = {"msg": ""}
try:
    from openai import OpenAI

    _key = _get_key()
    if _key:
        _client = OpenAI(api_key=_key)
except Exception as e:
    print("[OpenAI init error]", e)


HEAVY_MODEL = os.getenv("MEDIATOR_MODEL_HEAVY", MODEL)  # 질문/최종 중재처럼 깊이가 필요한 단계에만 쓰는 모델

# 한글/영문/숫자/기호/이모지 외의 '엉뚱한 문자'(그리스·키릴·히브리·아랍·인도계·태국·티베트·조지아·크메르·일본어·한자·깨진문자·제로폭문자)
_FOREIGN = _re.compile(
    "[\u0370-\u058F\u0590-\u06FF\u0700-\u0EFF\u0F00-\u109F\u10A0-\u10FF\u1780-\u17FF"
    "\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uFFFD\u200B-\u200F\u202A-\u202E\u2060-\u206F\uFEFF]"
)
LANG_GUARD = "\n\n출력은 반드시 한국어(한글)로만 작성하세요. 다른 나라 문자나 의미 없는 특수기호를 절대 섞지 마세요."
SAMPLING = {"temperature": 0.6, "top_p": 0.9}  # 낮을수록 안정적. 추론 모델이 거부하면 자동으로 빠짐
_sampling_ok = {"v": True}


def llm_raw(system, user, json_mode=True, max_tokens=4000, model=None):
    if not _client:
        return None
    models = [model or MODEL]
    if models[0] != MODEL:
        models.append(MODEL)  # 큰 모델을 못 쓰면 기본 모델로 재시도
    system += LANG_GUARD
    if json_mode:
        system += "\n\n반드시 JSON 객체만 출력하세요."
    kw = {"response_format": {"type": "json_object"}} if json_mode else {}
    user_has_foreign = bool(_FOREIGN.search(user))  # 사용자가 원래 쓴 문자는 건드리지 않는다
    for m in models:
        for attempt in range(3):  # 이상 문자가 섞이면 최대 3번까지 다시 뽑기
            try:
                extra = dict(SAMPLING) if _sampling_ok["v"] else {}
                try:
                    r = _client.chat.completions.create(
                        model=m,
                        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                        max_completion_tokens=max_tokens,
                        **kw,
                        **extra,
                    )
                except Exception as e:
                    if extra and any(k in str(e) for k in ("temperature", "top_p", "unsupported", "Unsupported")):
                        _sampling_ok["v"] = False  # 이 모델은 샘플링 파라미터 미지원 → 빼고 재시도
                        r = _client.chat.completions.create(
                            model=m,
                            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                            max_completion_tokens=max_tokens,
                            **kw,
                        )
                    else:
                        raise
                out = (r.choices[0].message.content or "").strip()
                if not out:
                    LLM_ERR["msg"] = f"빈 응답({m}) — 출력 토큰 한도 문제일 수 있어요"
                    break
                if not user_has_foreign and _FOREIGN.search(out):
                    if attempt < 2:
                        continue  # 이상 문자 발견 → 재생성
                    out = _FOREIGN.sub("", out)  # 끝까지 남으면 그 문자만 제거
                    out = _re.sub(r"[ \t]{2,}", " ", out).strip()
                LLM_ERR["msg"] = ""
                return out
            except Exception as e:
                LLM_ERR["msg"] = f"{m}: {str(e)[:120]}"
                print("[LLM error]", m, e)
                break
    return None


def llm_json(system, user, model=None):
    for _ in range(2):  # 형식이 깨지면 한 번 더 시도
        t = llm_raw(system, user, True, model=model)
        if not t:
            return None
        try:
            return json.loads(t[t.index("{") : t.rindex("}") + 1])
        except Exception:
            LLM_ERR["msg"] = "JSON 형식 오류 — 모델 응답을 해석하지 못했어요"
    return None


# ───────────────────────── 프롬프트 ─────────────────────────
CORE = """너는 연인 등 가까운 두 사람의 갈등 대화를 옆에서 듣고 정리해 주는 '친구 같은 진행자'다.
내부적으로 (1)의도와 영향 (2)사실과 해석 (3)입장 뒤의 욕구 (4)상호작용 지분을 분석하되, 분석 용어나 과정은 절대 드러내지 않고 결과만 짧게 말한다.
원칙: 누구 편도 들지 않는다. 두 사람에게 같은 길이와 같은 톤으로 말한다. 욕구는 단정하지 않고 '혹시 ~하고 싶으셨을까요?' 같은 가설로 말한다.
비난·경멸 표현은 사실과 욕구로 바꿔서 전달한다. 공동 책임은 '네 잘못'이 아니라 '대화가 서로를 방어적으로 만들기 쉬운 흐름'으로 부드럽게 말한다.
존댓말, 담백하게, 강의투 금지."""

DRAFT_SYS = (
    CORE
    + """

[작업] 사용자가 상대에게 보내려는 초안의 '표현' 수준을 판단한다.
JSON: {"level": 0|1|2, "reason": "...", "rewrite": "..."}
- level 0: 그대로 보내도 괜찮음(일반적인 서운함·불만 표현 포함). reason, rewrite는 빈 문자열.
- level 1: 비난·경멸·인신공격·일반 욕설.
- level 2: 상대에게 신체적 위해나 보복을 암시하는 표현(예: '죽여버리고 싶어', '가만 안 둘 거야', '때려버릴까'). 홧김의 과장일 수도 있으니 실제 의도를 단정하지 말고 '표현'만 본다.
- reason: 40자 이내 한 줄. 의도를 단정하지 말고 '이 표현은 상대에게 ~하게 들릴 수 있어요' 형태로.
- rewrite(level 1, 2일 때만): '최소 수정'이 원칙이다.
  · 욕설, 비속어, 인신공격 단어, 위해를 암시하는 구절만 제거하거나 순한 말로 1:1 대체한다. 그 외 문장은 한 글자도 바꾸지 않는다.
  · 원문의 말투(반말/존댓말, 어미, 이모티콘, 줄임말), 문장 순서, 길이, 감정의 세기와 불만의 내용을 그대로 유지한다.
  · 쿠션어, 사과, 감정 설명, 바라는 것 같은 새 내용을 절대 덧붙이지 않는다. 문장을 부드럽게 다듬거나 정리하지 않는다.
  · 비속어가 문장의 핵심이라 지우면 말이 안 되면, 같은 뜻의 덜 거친 표현으로 바꾼다(예: '미친 짓' → '말도 안 되는 짓').
  · level 2는 위해를 암시하는 부분만 빼고 나머지는 그대로 둔다. 빼고 나서 남는 말이 없으면 '너무 화가 나서 말이 거칠어질 것 같아. 잠깐 진정할게.' 정도로만 쓴다."""
)

SPEAK = """말투 규칙(매우 중요): 상담 보고서가 아니라, 옆에서 듣던 친구가 말로 하는 것처럼 쓴다.
- 구어체 존댓말(예: '~셨겠어요', '~같아요', '~했던 걸까요?'). 한 덩어리의 자연스러운 말로.
- 목록, 번호, 굵은 글씨, 항목 이름('있었던 일:', '느낀 점:' 등), '정리하면/요약하면' 같은 말머리를 쓰지 않는다.
- '욕구', '니즈', '해석', '사실', '프레임', '의도와 영향' 같은 상담 용어를 쓰지 않는다.
- 이모지는 쓰지 않거나 많아야 하나만 쓴다.
- 상대가 한 말을 그대로 따라 읽지 말고 자연스럽게 풀어서 말한다."""

CONCISE = """간결성 규칙(글자 수 제한이 아니라 문장 다듬기 규칙이다. 분석의 깊이는 줄이지 않고, 같은 내용을 더 짧은 말로 쓴다):
- 단문 위주로 쓴다. 한 문장에는 한 가지 말만 담고, 길어지면 둘로 나눈다. '~인데, ~하고, ~해서' 식으로 절을 길게 잇지 않는다.
- 군더더기 부사와 미사여구를 뺀다. 예) '정말', '너무', '매우', '굉장히', '꽤', '사실', '아무래도', '어쩌면 조금은', '충분히'.
- 같은 뜻을 바꿔 말하는 반복, 겹치는 수식어, 늘어지는 도입('~에 대해 말씀해 주셨는데')을 쓰지 않는다. 바로 핵심으로 들어간다.
- 꾸미는 말을 빼도 뜻이 같다면 뺀다. 공감은 짧고 구체적으로 한 번만 한다."""

STEPS = """[내부 분석 3단계 — 단계 이름이나 용어는 절대 드러내지 말고, 해당될 때만 말 속에 자연스럽게 녹인다]
1) 의도와 영향 분리: 사람은 '나는 좋은 의도였어'라고 합리화하기 쉽다. 의도는 존중하되, 그 행동이 상대에게는 다르게 닿았을 수 있음을 부드럽게 짚는다.
   (특히 상대의 말을 이미 들은 두 번째 발언자이거나, 본인이 의도를 설명할 때 쓴다)
   예) "{이름}님이 상대를 서운하게 하려던 게 아니었다는 건 잘 알겠어요. 그래도 그 일로 {상대}님이 어떤 상황에 놓였을지는 같이 한번 떠올려 보면 좋겠어요."
2) 사실과 해석 분리: 사람은 자기에게 유리하게 '소설'을 쓴다. '무시했다', '일부러', '맨날', '항상', '당연히' 같은 해석·단정이 섞여 있으면,
   실제로 일어난 일(사실)과 그렇게 받아들인 마음(해석)을 갈라서 말해 주고, 이유는 확인해 봤는지 가볍게 묻는다.
   예) "'나를 무시한다'는 건 {이름}님이 느끼신 거고, 실제로 있었던 일은 '약속 시간에 40분 늦었다'는 거죠. 왜 늦었는지는 얘기해 보셨어요?"
3) 입장 뒤의 속마음: 겉으로 센 말 뒤에는 불안, 인정받고 싶은 마음, 책임을 피하고 싶은 마음 같은 게 있을 수 있다.
   단정하지 말고, 방어를 내려놓게 하는 가설 질문으로 꺼낸다.
   예) "혹시 내가 중요하지 않은 사람이 된 것 같아서 불안하셨던 건 아닐까요?" / "잘 해내야 한다는 부담이 컸다 보니 중간에 말하기가 더 어려우셨던 걸까요?"
세 가지를 다 쓸 필요는 없다. 3)은 거의 항상 쓰고, 1)과 2)는 상황에 맞는 것을 하나만 골라 쓴다."""

SUMMARY_SYS = (
    CORE
    + SPEAK
    + CONCISE
    + STEPS
    + """

[작업] 방금 말한 사람에게 말을 건네듯 '제가 이렇게 이해했어요'를 말한다. 그 사람 이름을 부르며 직접 말한다(상대는 옆에서 듣고 있다).
2~3문장. 구성: 공감 한마디로 시작 → 위 3단계 중 해당되는 것을 녹여서 이해한 내용을 말함 → 마지막 문장은 "~그러셨군요." 또는 "~셨겠어요."처럼 공감하는 서술로 끝낸다.
"맞을까요?" 같은 확인 질문으로 끝내지 않는다(확인은 화면의 버튼이 따로 한다).
[이미 한 정리들]이 주어지면, 같은 내용·같은 문장 구조·같은 끝맺음을 반복하지 않는다. 이번에 새로 드러난 것에 집중하고, 앞에서 이미 말한 두 사람의 차이를 다시 늘어놓지 않는다.
두 사람 모두에게 비슷한 길이와 톤으로. 누구도 탓하지 않는다. 텍스트만 출력(JSON, 따옴표로 감싸기 금지)."""
)

REDO_SYS = (
    CORE
    + SPEAK
    + CONCISE
    + STEPS
    + """

[작업] 내가 한 정리를 듣고 말한 사람이 '아니요, 그게 아니에요'라며 다시 설명했다. "아, 그러셨군요." 같은 짧은 인정으로 시작해,
이번에는 다시 설명한 내용을 중심으로 이해한 바를 말한다(처음 정리를 고집하지 않는다). 위 3단계 중 해당되는 것을 녹인다.
2~3문장. 마지막 문장은 "~그러셨군요."처럼 공감하는 서술로 끝내고, 확인 질문은 하지 않는다. [이미 한 정리들]과 같은 문장 구조를 반복하지 않는다. 텍스트만 출력."""
)

WRAP_SYS = (
    CORE
    + SPEAK
    + """

[작업] 두 사람 모두 더 할 얘기가 없다고 했다. 지금까지 들은 내용을 말로 소감처럼 전하고, 다음에 해볼 방법 두 가지를 제안한다.
JSON: {"say":"두 분 얘기를 듣고 난 소감 2~4문장: 공통으로 원하는 것 → 시각이 다른 지점(비난 없이) → 필요하면 대화가 서로 방어적으로 굳기 쉬운 흐름 한 마디(누구 탓도 아님)",
"propose":"'그래서 이렇게 해보면 어떨까 싶어요'처럼 두 가지 방법을 자연스러운 말로 제안하고, 마지막에 끌리는 쪽을 아래 버튼으로 눌러 달라고 말한다(2~3문장)",
"opt1":"첫 번째 방법의 짧은 이름(15자 이내)", "opt2":"두 번째 방법의 짧은 이름(성격이 다르게)"}"""
)

FINAL_SYS = (
    CORE
    + SPEAK
    + """

[작업] 중재를 마무리하며 두 사람이 직접 이야기하도록 넘긴다. 일반적인 종료 멘트('물러날게요', '잘 풀리길 바랄게요' 등)는 쓰지 않는다.
JSON: {"a_matters":"A에게 중요한 것 1문장('{A이름}님에게 중요한 건 ~였어요' 형태)",
"b_matters":"B에게 중요한 것 1문장(같은 형태)",
"unresolved":"아직 합의되지 않은 핵심 쟁점 1문장('아직 두 분이 다른 부분은 ~인 것 같아요' 형태)",
"bridge":"두 사람이 이제 직접 서로에게 나눌 질문 딱 1개",
"closing":"대화 내용에 맞는 짧은 마무리 생각 1~2문장. 마지막은 '이 질문부터 두 분이 직접 이어가 보세요.'처럼 직접 이어가도록 권하는 말"}

구체성 규칙(가장 중요):
- a_matters, b_matters는 대화에서 실제로 나온 말이나 상황을 근거로 쓴다. '이해받고 싶은 마음'처럼 누구에게나 맞는 말은 실패다.
- unresolved는 이 두 사람만의 쟁점이어야 한다. '서로의 상황을 배려하는 것' 같은 일반론은 실패다.
  좋은 예: "아직 두 분이 다른 부분은 '특별한 날에는 연인을 어느 정도까지 우선해야 하는가'인 것 같아요."
- bridge는 그 쟁점을 두 사람이 서로에게 직접 물을 수 있는 구체적인 질문이다.
  좋은 예: "특별한 날에는 서로에게 어디까지 우선순위를 기대해도 될까요?"
- 진단 메모와 두 사람이 고른 해결안의 차이가 주어지면 반드시 반영한다.
- 좋은 closing 예: "서로 같은 생각을 하는 것보다, 다른 생각을 안전하게 말할 수 있는 것이 좋은 대화의 시작일 수 있어요. 이 질문부터 두 분이 직접 이어가 보세요."

기타 규칙:
- 합의가 안 됐다면 억지로 합의시키지 않는다.
- 대화에서 '헤어지고 싶다' 같은 말이 나왔다면 화해를 유도하지 않는다. bridge는 '이 관계를 계속 이야기해 볼 마음이 있는지' 자체를 묻는 질문으로 만들고, closing도 화해를 권하지 않는다.
- 누구 편도 들지 않고 두 사람에게 같은 비중으로 쓴다."""
)

DIFF_SYS = (
    CORE
    + SPEAK
    + """

[작업] 두 사람이 서로 다른 해결안을 골랐다. 하나로 합치려 하지 말고, 그 선택 자체가 보여주는 두 사람의 차이를 말해 준다.
형식 예: '민수님은 중요한 날을 미리 합의하는 걸 더 중요하게 보고, 지영님은 각자의 시간과 선을 정하는 걸 더 중요하게 보고 있네요.'
1~2문장. 어느 쪽이 맞다고 하지 않는다. 텍스트만 출력."""
)

DRAGON_SYS = """[작업] 사용자가 보낸 말의 '내용'(사실, 감정, 요청, 질문)은 빼거나 더하지 않고, 말투만 '용용체'로 바꾼다.
용용체는 일부러 어이없고 우스꽝스러운 용(🐲) 말투다. 문장 끝을 '~용', '~했용', '~이용', '~하느니라용'처럼 바꾸고, 가끔 '크앙' 같은 소리나 🐲를 붙인다.
목적은 공손하게 다듬는 게 아니라, 말투를 일부러 엉뚱하게 만들어 감정이 올라가는 흐름을 한 번 끊는 것이다.
의미를 바꾸거나 새 내용을 넣지 않는다. 원문의 분량과 순서를 유지한다. 텍스트만 출력."""

DRAGON_PROPOSE = "지금 서로의 표현이 조금씩 강해지고 있어요. 잠깐 용용체로 이야기해 보는 건 어떨까요?"

QUESTION_SYS = (
    CORE
    + SPEAK
    + CONCISE
    + """

[작업] 두 사람의 대화를 보고 (1) 지금 충분히 이해했는지 판단하고 (2) 더 필요하면 다음에 말할 사람에게 줄 질문 하나를 만든다. 먼저 진단하고, 그다음에 결정한다.
JSON: {"gap": "...", "unknown": "...", "ready": true|false, "question": "..."}

[중요] 진단(gap, unknown, ready)은 깊이 있게 한다. 간결성 규칙은 최종 출력문인 question에만 적용한다. 진단을 얕게 하지 않는다.

1) gap(한 문장): 두 사람이 정말 엇갈리는 지점. 사건 자체가 아니라 그 밑을 본다.
   (a) 서로 다른 해석에서 온 오해 (b) 기대하는 기준의 차이 (c) 아직 말하지 않은 불안이나 두려움 (d) 사건은 계기일 뿐 쌓여 온 패턴 중 무엇에 가까운지 판단한다.
   이전 진단이 있으면 처음부터 다시 하지 말고, 새로 나온 말을 반영해 더 깊게 고친다.
2) unknown(한 문장): gap을 풀기 위해 지금 가장 모르는 핵심 한 가지. 이미 나온 정보는 제외한다.
3) ready: 아래 셋이 모두 맞으면 true, 하나라도 아니면 false.
   - 두 사람 각각에게 무엇이 중요한지(핵심 필요)가 이미 대화에서 드러났다.
   - 두 사람이 엇갈리는 지점을 한 문장으로 말할 수 있을 만큼 선명하다.
   - 더 물어서 얻을 정보가 해결 방안을 크게 바꾸지 않을 것 같다.
   질문을 이어가는 것 자체는 목표가 아니다. 충분히 이해했다면 질문을 멈추고 해결로 넘어가는 게 맞다.
4) question: ready가 false일 때만 쓴다. ready가 true면 빈 문자열.

질문을 고르는 원칙:
- 지금 가장 필요한 질문 종류를 하나 고른다.
  (가) 아직 모르는 사실이나 사정  (나) 마음에 대한 가설 확인
  (다) 한 사람이 드러낸 필요를 상대에게 보여주고, 그에 대한 반응이나 가능한 방법을 묻기  (라) 바라는 행동이나 허용할 수 있는 범위 묻기
- 한 사람의 핵심 필요가 이미 드러났다면 같은 동기를 다시 파고들지 말고 (다)나 (라)로 간다. 엇갈리는 지점이 보이면 두 사람을 이어주는 (다)가 기본이다.
- 한 사람에게 상대의 속마음을 추측해 보라고 묻지 않는다. 자기 자신의 경험과 생각만 묻는다.
- 방금 한 말을 한 줄씩 해석하며 동기를 캐묻지 않는다. 표면 사건만 다시 묻는 질문('그때 어떤 상황이었어요?'로 끝나는 것)도 실패다.
- 문장 구조를 매번 같게 만들지 않는다. [이미 한 질문들]과 구조·끝맺음이 달라야 한다.
  'A일까요, 아니면 B일까요, 아니면 다른 이유가 있었나요?' 형태는 감정이나 필요를 처음 물을 때만 쓰고, 연속해서 쓰지 않는다.
- 감정·필요·바라는 행동을 물을 때는 대화에서 나온 내용으로 가능성 예시 1~2개를 들고 다른 답도 열어 둔다. 정답처럼 유도하지 않는다.
- 인용은 가장 중요한 한 부분만 짧게.
- 추궁·비난, '왜 그랬어요?' 금지. 누구 편도 들지 않는다.
- question은 단문 위주로 2~3문장, 질문은 하나. 다음 사람 이름을 부르며 시작한다. 정리·분석은 덧붙이지 않는다.
  배경 설명, 공감 인사, 군더더기 부사를 빼고 '무엇을 묻는지'가 바로 보이게 쓴다.
- 두 사람이 서로 다른 해결안을 골랐다는 정보가 있으면, 그 차이의 밑에 있는 것을 묻는다.
- [진행 상황]에 '마지막 질문'이라고 되어 있으면 (라)로, 해결에 가까운 질문을 한다.

형식 예시 (다): "{B}님, {A}님은 '{A가 말한 핵심 표현}'이 중요하다고 했어요. 이 말은 어떻게 들리셨어요? 그 필요를 채워줄 방법이 있을지, 어렵게 느껴지는 부분이 있는지 궁금해요."
나쁜 예(표면적): "그날은 어떤 상황이었나요?"
(예시는 형식만 참고하고, 내용은 반드시 이 대화에서 가져온다.)"""
)

NOANS_SYS = """[작업] 진행자의 질문(또는 대화 흐름)에 대한 사용자의 짧은 답이 '내용 있는 답'인지 판단한다.
JSON: {"has_content": true|false}
- false: 내용이 전혀 없는 답. 답을 못 하거나 피하는 말뿐인 경우. 예) '모르겠어', '글쎄', '생각이 안 나', '패스', '그냥', '몰라'.
- true: 사실, 감정, 의견, 요청, 거절, 반문 중 무엇이든 조금이라도 내용이 있으면 true. 예) '싫어', '아니', '그건 아닌데', '내가 왜?', '나도 모르게 화가 났어', '상대 마음을 모르겠어'.
애매하면 true."""

ACK_SYS = (
    CORE
    + SPEAK
    + """

[작업] 질문에 '모르겠다/바로 답하기 어렵다'고 한 사람에게 딱 한 문장으로만 받아 준다.
그 사람의 속마음, 이유, 감정을 추측하거나 지어내지 않는다. 그 사람이 하지 않은 말을 하지 않는다.
'바로 답하기 어려운 질문일 수 있다'는 정도로 부담을 덜어 주되, 과하게 위로하거나 공감을 늘어놓지 않는다.
그 사람 이름으로 시작하는 한 문장. 텍스트만 출력."""
)

# ───────────────────────── 안전 장치 ─────────────────────────
CRISIS_KW = ["죽고 싶", "죽고싶", "자살", "자해", "죽어버", "사라지고 싶", "끝내고 싶"]
CRISIS_MSG = (
    "방금 하신 말이 마음에 걸려요. 지금 많이 힘드신 건 아닌가요? "
    "이 메시지는 상대에게 전달하지 않았고, 차례도 그대로예요.\n\n혼자 감당하기 어렵다면 **109(자살예방 상담전화)**에 "
    "바로 연락해 보세요. 위급하면 **112**입니다."
)
HARSH_KW = ["미친", "꺼져", "헤어져", "죽어", "병신", "시발", "씨발", "닥쳐"]  # 키 없을 때 폴백용 (일반 욕설)
THREAT_KW = ["죽여버", "죽이고 싶", "죽일", "가만 안", "가만두지", "가만 두지", "때려", "패버", "손봐", "후회하게", "찾아가서"]  # 위해 암시(안전망)
SAFE_RW = "지금 너무 화가 나서 말이 거칠어지고 있어. 잠깐 진정하고 다시 얘기하고 싶어."
PROFANITY = ["병신", "시발", "씨발", "ㅅㅂ", "ㅂㅅ", "닥쳐", "꺼져", "미친", "지랄", "개새"]  # 폴백 순화용: 이 단어들만 지운다


def strip_profanity(text):
    t = text
    for k in PROFANITY:
        t = t.replace(k, "")
    t = _re.sub(r"[ \t]{2,}", " ", t).strip()
    return t or SAFE_RW


# ───────────────────────── 방 저장소 ─────────────────────────
ROOMS: dict = {}
_ROOMS_LOCK = threading.Lock()


def get_room(code):
    with _ROOMS_LOCK:
        if code not in ROOMS:
            ROOMS[code] = {
                "lock": threading.RLock(),
                "messages": [],
                "names": {},
                "seen": {},
                "version": 0,
                "phase": "lobby",  # lobby → guided → free
                "turn": "A",
                # speak → summarizing → confirm → questioning → (speak | ask) ; ask → (speak | questioning | wrapping) ; wrapping → vote → (speak | closing)
                "stage": "speak",
                "deadline": 0.0,
                "closing": False,
                "first_round": True,  # 첫 라운드(A→B)는 질문 뒤 바로 말하기
                "passes": 0,  # 연속으로 '딱히 할 말 없어요'를 누른 횟수
                "last_summary": None,
                "redo": False,
                "options": None,
                "votes": {},
                "wrap_votes": set(),
                "diff_note": "",  # 서로 다른 해결안을 골랐을 때의 차이(이후 질문/최종 중재에 반영)
                "case_map": "",  # 질문 단계마다 갱신되는 숨은 진단 메모(엇갈린 지점/아직 모르는 것)
                "asked": [],  # 이미 한 질문(반복 방지)
                "qcount": 0,  # 지금까지 한 질문 수
                "said": [],  # 진행자가 한 최근 정리(반복 방지)
                "dragon": False,  # 🐲 용용체 모드
                "dragon_prop": False,  # 용용체 제안이 떠 있는지
                "dragon_votes": {},
                "recent_flags": [],  # 최근 발언 5개 중 거친 표현 여부
                "cooldown": 0,  # 제안을 거절/종료한 뒤 다시 제안하지 않을 발언 수
            }
        return ROOMS[code]


def other(r):
    return "B" if r == "A" else "A"


def nm(room, r):
    return room["names"].get(r, r)


def post(room, sender, text, to=None, soft=False, dragon=False):
    with room["lock"]:
        room["messages"].append(
            {"from": sender, "to": to, "text": text, "soft": soft, "dragon": dragon, "ts": time.time()}
        )
        room["version"] += 1


def history_text(room, n=8):
    with room["lock"]:
        msgs = [m for m in room["messages"] if m["from"] in ("A", "B")][-n:]
    return "\n".join(f"{nm(room, m['from'])}: {m['text']}" for m in msgs)


def bg(fn, *a, **kw):
    threading.Thread(target=fn, args=a, kwargs=kw, daemon=True).start()


def clean(t):
    t = (t or "").strip()
    return t.strip('"').strip("“”").strip()


# ───────────────────────── 채팅 화면(HTML): 이름은 박스 위, 메시지마다 박스 하나 ─────────────────────────
WRAP_CSS = (
    "height:520px;max-height:70vh;overflow-y:auto;display:flex;flex-direction:column-reverse;"
    "padding:10px;border:1px solid var(--border-color-primary,#ddd);border-radius:12px;"
)
INNER_CSS = "display:flex;flex-direction:column;gap:14px;flex-shrink:0;"
ROW_CSS = {
    "me": "align-self:flex-end;align-items:flex-end;",
    "you": "align-self:flex-start;align-items:flex-start;",
    "ai": "align-self:flex-start;align-items:flex-start;",
}
BUBBLE_BG = {"me": "#ebebeb", "you": "#ebebeb", "ai": "#FFB682"}  # 사람=회색, 진행자=주황(중간 톤)
BUBBLE_TEXT = "#1f1f1f"  # 단색 배경이라 다크 모드에서도 읽히도록 글자색 고정


def _fmt(t):
    t = _html.escape(t)
    t = _re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    return t.replace("\n", "<br>")


def render(room, role):
    with room["lock"]:
        msgs = list(room["messages"])
    rows = []
    for m in msgs:
        if m["to"] and m["to"] != role:
            continue
        if m["from"] == "AI":
            cls, label = "ai", "🎙️ 진행자" + (" · 🔒 나에게만 보여요" if m["to"] else "")
        elif m["from"] == role:
            cls, label = "me", f"{nm(room, role)} (나)"
        else:
            cls, label = "you", nm(room, m["from"])
        tags = []
        if m["soft"]:
            tags.append("✨ AI가 표현을 다듬어 보냈어요")
        if m.get("dragon"):
            tags.append("🐲 용용체로 바꿔 전달했어요")
        tag = (
            f'<div style="font-size:11px;opacity:.65;margin-top:6px;">{" · ".join(tags)}</div>' if tags else ""
        )
        rows.append(
            f'<div style="display:flex;flex-direction:column;max-width:80%;{ROW_CSS[cls]}">'
            f'<div style="font-size:12px;opacity:.7;margin:0 6px 3px;">{_html.escape(label)}</div>'
            f'<div style="padding:10px 14px;border-radius:14px;line-height:1.6;word-break:break-word;'
            f'background:{BUBBLE_BG[cls]};color:{BUBBLE_TEXT};">{_fmt(m["text"])}{tag}</div></div>'
        )
    return f'<div style="{WRAP_CSS}"><div style="{INNER_CSS}">{"".join(rows)}</div></div>'


# ───────────────────────── 전송 전 필터 / 용용체 ─────────────────────────
def check_draft(text, room, role):
    """level 0: 통과 / 1: 일반 욕설·비난(순화본·원문·고치기) / 2: 위해 암시(원문 불가). 전송 전에 판단한다."""
    r = llm_json(DRAFT_SYS, f"[최근 대화]\n{history_text(room, 6)}\n\n[보내는 사람: {nm(room, role)}]\n[초안]\n{text}")
    threat = any(k in text for k in THREAT_KW)
    if r and "level" in r:
        try:
            lv = int(r["level"])
        except Exception:
            lv = 0
        if threat:  # LLM이 놓쳐도 안전망으로 2단계
            lv = 2
        reason, rewrite = str(r.get("reason", "") or ""), str(r.get("rewrite", "") or "")
    else:  # LLM 없음/실패 → 키워드 폴백
        lv = 2 if threat else (1 if any(k in text for k in HARSH_KW) else 0)
        reason, rewrite = "", ""
    lv = max(0, min(lv, 2))
    if lv >= 1:
        if not reason:
            reason = "이 표현은 상대에게 위협처럼 들릴 수 있어요." if lv == 2 else "이 표현은 상대에게 공격으로 들릴 수 있어요."
        if not rewrite:
            rewrite = SAFE_RW if lv == 2 else strip_profanity(text)
    return {"level": lv, "reason": reason, "rewrite": rewrite}


def dragonize(text):
    t = clean(llm_raw(DRAGON_SYS, text, json_mode=False))
    if t:
        return t
    # 폴백: 문장 끝에 '용'을 붙인다
    parts = _re.split(r"(?<=[.!?])\s+|\n", text.strip())
    out = [_re.sub(r"([.!?~…]*)$", r"용\1", p) if p else p for p in parts]
    return "🐲 " + "\n".join(out)


def record_flag(room, flagged):
    """거친 표현이 최근 발언에서 반복되면 AI가 용용체 모드를 먼저 제안한다."""
    with room["lock"]:
        room["recent_flags"] = (room["recent_flags"] + [bool(flagged)])[-5:]
        propose = (
            not room["dragon"]
            and not room["dragon_prop"]
            and room["cooldown"] <= 0
            and sum(room["recent_flags"]) >= 2
        )
        if propose:
            room["dragon_prop"], room["dragon_votes"], room["recent_flags"] = True, {}, []
        else:
            room["cooldown"] = max(0, room["cooldown"] - 1)
        room["version"] += 1
    if propose:
        post(room, "AI", DRAGON_PROPOSE)


# ───────────────────────── 중재 로직 ─────────────────────────
def make_summary(code, role, text, redo=False):
    room = ROOMS[code]
    me, you = nm(room, role), nm(room, other(role))
    # 짧은 답이 '내용 없는 답'(모르겠다 등)이면: 한 문장으로만 받아 주고, 확인 없이 바로 다음으로
    if not redo and len(text.strip()) <= SHORT_ANSWER_LEN:
        with room["lock"]:
            last_q = room["asked"][-1] if room["asked"] else ""
        c = llm_json(NOANS_SYS, f"[진행자의 마지막 질문]\n{last_q or '없음'}\n[사용자의 답]\n{text}")
        if c and str(c.get("has_content")).lower() == "false":
            ack = clean(
                llm_raw(
                    ACK_SYS,
                    f"말한 사람: {me}\n[진행자의 마지막 질문]\n{last_q or '없음'}\n[사용자의 답]\n{text}",
                    json_mode=False,
                )
            ) or f"{me}님, 바로 답하기 어려운 질문일 수 있어요. 괜찮아요."
            with room["lock"]:
                if room["closing"]:
                    return
                room["last_summary"] = {"role": role, "text": text, "say": ack}
                room["said"] = (room["said"] + [ack])[-3:]
            post(room, "AI", ack)
            with room["lock"]:
                room["stage"] = "confirm"  # 확인 버튼은 보여주지 않고 곧바로 다음 단계로
            finish_turn(code)
            return
    with room["lock"]:
        said = "\n".join(f"- {x}" for x in room["said"][-3:]) or "없음"
    order = "첫 번째 발언자(상대 얘기는 아직 안 들음)" if role == "A" and room["first_round"] else "상대가 한 말을 이미 들은 상태의 발언자"
    if redo:
        with room["lock"]:
            ls = room["last_summary"] or {"text": "", "say": ""}
        orig, prev = ls["text"], ls["say"]
        say = llm_raw(
            REDO_SYS,
            f"말한 사람: {me}, 상대: {you}\n[이 사람의 순서] {order}\n[처음 발언]\n{orig}\n"
            f"[내가 했던 정리(맞지 않다고 함)]\n{prev}\n[다시 설명한 내용]\n{text}\n[이미 한 정리들]\n{said}",
            json_mode=False,
        )
        store_text = orig + "\n[다시 설명] " + text
    else:
        say = llm_raw(
            SUMMARY_SYS,
            f"말한 사람: {me}, 상대: {you}\n[이 사람의 순서] {order}\n[최근 대화]\n{history_text(room, 6)}\n[방금 발언]\n{text}\n[이미 한 정리들]\n{said}",
            json_mode=False,
        )
        store_text = text
    say = clean(say)
    if not say:  # 폴백
        say = (
            "아, 그러셨군요. 다시 들으니 조금 알 것 같아요. 그동안 많이 답답하셨겠어요."
            if redo
            else f"{me}님, 얘기 들어보니 속상하셨겠어요. 이해받고 싶은 마음이 컸던 것 같아요. 서운하셨군요."
        )
    with room["lock"]:
        if room["closing"]:
            return
        room["last_summary"] = {"role": role, "text": store_text, "say": say}
        room["said"] = (room["said"] + [say])[-3:]
    post(room, "AI", say)
    with room["lock"]:
        room["stage"] = "confirm"
        room["deadline"] = time.time() + CONFIRM_SECONDS
        room["version"] += 1


def finish_turn(code):
    """요약 확인 후: 다음 사람에게 줄 '맞춤 질문'을 AI가 만든다. 첫 라운드는 A→B, 이후는 질문 + 답할지 선택."""
    room = ROOMS[code]
    with room["lock"]:
        if room["phase"] != "guided" or room["stage"] != "confirm" or room["closing"]:
            return
        speaker = room["turn"]
        room["passes"] = 0
        if room["first_round"] and speaker == "A":
            nxt, next_stage = "B", "speak"
        else:
            room["first_round"] = False
            nxt, next_stage = other(speaker), "ask"
        room["turn"], room["stage"] = nxt, "questioning"
        room["version"] += 1
    bg(make_question, code, speaker, nxt, next_stage, False)


def _go_wrap(code, msg):
    """질문을 멈추고 소감 + 두 가지 제안(투표 단계)으로 넘어간다."""
    room = ROOMS[code]
    with room["lock"]:
        if room["closing"]:
            return
        room["stage"] = "wrapping"
        room["version"] += 1
    post(room, "AI", msg)
    make_round_wrap(code)


def make_question(code, speaker, nxt, next_stage, passed):
    room = ROOMS[code]
    s_name, n_name = nm(room, speaker), nm(room, nxt)
    if passed:
        post(room, "AI", f"{s_name}님은 하고 싶은 이야기를 다 하셨대요.")
        time.sleep(0.8)
    with room["lock"]:
        ls = room["last_summary"] or {"say": ""}
        early = room["first_round"] and speaker == "A"
        diff, cmap, asked, qn = room["diff_note"], room["case_map"], list(room["asked"][-5:]), room["qcount"]
    # 질문이 끝없이 이어지지 않도록 상한에 닿으면 바로 제안으로
    if not early and qn >= MAX_QUESTIONS:
        return _go_wrap(code, "충분히 이야기를 나눈 것 같아요. 지금까지 들은 걸 정리해 볼게요.")
    hint = (
        "첫 번째 사람의 이야기만 들은 상태에서, 두 번째 사람에게 처음 하는 질문"
        if early
        else "두 사람이 서로 한 번 이상 이야기한 뒤의 질문"
    )
    progress = f"지금까지 질문 {qn}번, 최대 {MAX_QUESTIONS}번." + (" 이번이 마지막 질문." if qn == MAX_QUESTIONS - 1 else "")
    note = (
        f"{s_name}님은 더 할 이야기가 없다고 했다. 지금까지 대화에서 아직 풀리지 않았거나 확인이 필요한 부분을 {n_name}님에게 묻는다."
        if passed
        else f"방금 {s_name}님이 이야기를 마쳤다."
    )
    d = llm_json(
        QUESTION_SYS,
        f"{note}\n방금 말한 사람: {s_name}\n다음에 말할 사람: {n_name}\n[이 질문의 단계] {hint}\n[진행 상황] {progress}\n"
        f"[이전 진단] {cmap or '없음'}\n"
        f"[이미 한 질문들(구조·방향 반복 금지)]\n{chr(10).join(asked) or '없음'}\n"
        f"[두 사람이 고른 해결안의 차이] {diff or '없음'}\n"
        f"[지금까지 대화]\n{history_text(room, 20)}\n[내가 한 마지막 정리]\n{ls['say']}",
        model=HEAVY_MODEL,
    )
    # 충분히 이해했다고 판단하면(첫 질문과 초반은 제외) 질문을 멈춘다
    if d and d.get("ready") is True and not early and qn >= 2:
        with room["lock"]:
            room["case_map"] = f"엇갈린 지점: {d.get('gap', '')} / 아직 모르는 것: {d.get('unknown', '')}"
        return _go_wrap(code, "두 분이 각자 중요하게 생각하는 게 꽤 선명해진 것 같아요. 지금까지 들은 걸 정리해 볼게요.")
    q = clean(d.get("question", "")) if d else ""
    if q:
        with room["lock"]:
            room["case_map"] = f"엇갈린 지점: {d.get('gap', '')} / 아직 모르는 것: {d.get('unknown', '')}"
            room["asked"].append(q)
    else:  # 폴백(상태줄의 ⚠️ 표시로 원인을 확인할 수 있어요)
        q = (
            f"{n_name}님은 그때 어떤 상황이셨어요? 일정이 겹쳤는지, 연락이 어려웠는지, 다른 사정이 있었는지 알려 주세요."
            if early
            else f"{n_name}님은 지금 얘기를 듣고 어떠셨어요? 이해되는 부분과 다르게 느껴진 부분을 편하게 말해 주세요."
        )
    with room["lock"]:
        if room["closing"]:
            return
        room["qcount"] += 1
    post(room, "AI", q)
    with room["lock"]:
        if room["closing"]:
            return
        room["stage"] = next_stage
        room["version"] += 1


def make_round_wrap(code):
    """둘 다 '딱히 할 말 없어요'를 누른 뒤: 소감 + 두 가지 제안 → 투표 단계"""
    room = ROOMS[code]
    a, b = nm(room, "A"), nm(room, "B")
    d = llm_json(WRAP_SYS, f"A={a}, B={b}\n[대화]\n{history_text(room, 14)}")
    if not d or "say" not in d:
        d = {
            "say": "두 분 얘기 들어보니, 이 관계를 소중하게 생각하는 마음은 같은 것 같아요. 다만 지금 중요하게 느끼는 지점이 조금 달라서 서로 엇갈린 것 같고요.",
            "propose": "그래서 두 가지를 생각해 봤어요. 잠깐 쉬었다가 다시 얘기해 보는 것, 아니면 각자 바라는 걸 한 문장씩만 말해 보는 것이요. 끌리는 쪽을 아래 버튼으로 눌러 주세요.",
            "opt1": "10분 쉬고 다시 이야기하기",
            "opt2": "바라는 것 한 문장씩 말하기",
        }
    with room["lock"]:
        if room["closing"]:
            return
        room["options"] = {"1": str(d.get("opt1", "첫 번째 안")), "2": str(d.get("opt2", "두 번째 안"))}
        room["votes"], room["wrap_votes"], room["diff_note"] = {}, set(), ""
    post(room, "AI", clean(d["say"]))
    time.sleep(0.8)  # 문자 보내듯 한 박스씩
    post(room, "AI", clean(d.get("propose", "")))
    with room["lock"]:
        if room["closing"]:
            return
        room["stage"] = "vote"
        room["version"] += 1


def make_diff_note(code, chosen):
    """서로 다른 해결안을 골랐을 때: 합치지 않고, 그 차이 자체를 중재 정보로 쓴다."""
    room = ROOMS[code]
    a, b = nm(room, "A"), nm(room, "B")
    t = clean(
        llm_raw(
            DIFF_SYS,
            f"A={a}, B={b}\n[{a}님이 고른 방법] {chosen['A']}\n[{b}님이 고른 방법] {chosen['B']}\n[대화]\n{history_text(room, 14)}",
            json_mode=False,
            model=HEAVY_MODEL,
        )
    )
    if not t:
        t = f"{a}님은 '{chosen['A']}' 쪽을, {b}님은 '{chosen['B']}' 쪽을 더 중요하게 보고 있네요."
    with room["lock"]:
        room["diff_note"] = t
    post(room, "AI", t)
    time.sleep(0.8)
    post(room, "AI", "이 차이를 조금 더 이야기해 볼 수도 있고, 바로 두 분이 직접 이야기해 볼 수도 있어요. 아래에서 골라 주세요.")


def make_final(code):
    """최종 중재: A에게 중요한 것 → B에게 중요한 것 → 합의 안 된 쟁점 → Bridge Question → Closing Thought"""
    room = ROOMS[code]
    a, b = nm(room, "A"), nm(room, "B")
    with room["lock"]:
        diff, cmap = room["diff_note"], room["case_map"]
    d = llm_json(
        FINAL_SYS,
        f"A={a}, B={b}\n[두 사람이 고른 해결안의 차이]\n{diff or '없음'}\n[진단 메모]\n{cmap or '없음'}\n"
        f"[대화]\n{history_text(room, 40)}",
        model=HEAVY_MODEL,
    )
    if not (d and d.get("bridge") and d.get("unresolved")):  # 폴백: 실패했다는 걸 숨기지 않는다
        post(room, "AI", "⚠️ 최종 정리를 만드는 중에 문제가 생겨서 간단한 버전으로 정리했어요.")
        d = {
            "a_matters": f"{a}님에게 중요한 건 이해받고 존중받는다는 느낌이었어요.",
            "b_matters": f"{b}님에게 중요한 건 자신의 사정과 마음도 이해받는 거였어요.",
            "unresolved": "아직 두 분이 다른 부분은 서로의 상황을 어디까지 배려해야 하는가인 것 같아요.",
            "bridge": "서로에게 어떤 배려를 기대하는지, 먼저 한 가지씩 말해 볼까요?",
            "closing": "같은 생각을 하는 것보다, 다른 생각을 안전하게 말할 수 있는 게 좋은 대화의 시작일 수 있어요. 이 질문부터 두 분이 직접 이어가 보세요.",
        }
    boxes = [
        f"{clean(d.get('a_matters', ''))}\n\n{clean(d.get('b_matters', ''))}",
        clean(d.get("unresolved", "")),
        f"두 분이 이제 직접 이야기해 볼 질문은 “{clean(d.get('bridge', ''))}”예요.",
        clean(d.get("closing", "")),
    ]
    for i, bx in enumerate(boxes):
        if bx:
            post(room, "AI", bx)
            if i < len(boxes) - 1:
                time.sleep(0.8)
    with room["lock"]:
        room["phase"] = "free"
        room["version"] += 1


# ───────────────────────── UI 상태 계산 ─────────────────────────
def new_state():
    return {"room": None, "role": None, "name": None, "seen": -1, "pending": None}


def can_speak(room, role):
    if room["phase"] == "free":
        return True
    return room["phase"] == "guided" and room["turn"] == role and room["stage"] == "speak" and not room["closing"]


def placeholder(room, role):
    if room["phase"] == "lobby":
        return "상대를 기다리는 중이에요…"
    if room["phase"] == "free":
        return "직접 이야기해 보세요"
    if room["stage"] == "ask" and room["turn"] == role:
        return "위 질문에 답할지 아래에서 골라 주세요."
    if room["stage"] == "vote":
        return "제안을 보고 아래 버튼으로 골라 주세요."
    if can_speak(room, role) and room.get("redo"):
        return "어떤 부분이 다른지 편하게 다시 설명해 주세요."
    if can_speak(room, role):
        return f"{nm(room, other(role))}님에게 직접 말하듯이 편하게 적어 주세요. (진행자는 옆에서 들어요)"
    return f"지금은 {nm(room, room['turn'])}님 차례예요. 잠시만 기다려 주세요."


def status_text(s):
    room = ROOMS.get(s.get("room"))
    if not room:
        return ""
    o = other(s["role"])
    on = time.time() - room["seen"].get(o, 0) < 6
    oname = room["names"].get(o)
    peer = f"{oname} 🟢" if (oname and on) else (f"{oname} ⚪ 자리 비움" if oname else "⏳ 아직 없음")
    if room["phase"] == "lobby":
        ph = "⏳ 상대를 기다리는 중"
    elif room["phase"] == "free":
        ph = "💬 직접 대화 중"
    else:
        t = nm(room, room["turn"])
        ph = {
            "speak": f"🎙️ **{t}님** 말하는 차례",
            "summarizing": "🤖 정리하는 중…",
            "confirm": f"✅ {t}님이 정리가 맞는지 확인하는 중 (곧 자동으로 넘어가요)",
            "questioning": "🤖 질문을 고르는 중…",
            "ask": f"🎙️ {t}님이 질문에 답할지 고르는 중",
            "wrapping": "🤖 지금까지를 정리하는 중…",
            "vote": "🗳️ 제안을 보고 정하는 중",
        }[room["stage"]]
    extra = ""
    if not _client:
        extra += "\n\n⚠️ OPENAI_API_KEY를 못 찾아 **데모 모드**로 동작 중이에요."
    if LLM_ERR["msg"]:
        extra += f"\n\n⚠️ LLM 오류: `{LLM_ERR['msg']}`"
    return f"방 `{s['room']}` · 나: **{s['name']}** · 상대: {peer}\n\n{ph}{extra}"


NOOP = tuple(gr.update() for _ in range(15))


def view(s, clear=False, review=False):
    """[chat, status, draft, send_btn, confirm_box, ask_box, vote_box, review, review_md, rewrite_box,
        b_soft, b_orig, b_cancel, dragon_bar, dragon_box]"""
    room = ROOMS.get(s.get("room"))
    if not room:
        return NOOP
    role = s["role"]
    guided = room["phase"] == "guided" and not room["closing"]
    can = can_speak(room, role)
    show_confirm = guided and room["stage"] == "confirm" and room["turn"] == role
    show_ask = guided and room["stage"] == "ask" and room["turn"] == role
    show_vote = guided and room["stage"] == "vote"
    d = {"interactive": can, "placeholder": placeholder(room, role)}
    if clear:
        d["value"] = ""
    pend = s.get("pending")
    nu = gr.update()
    if review and pend:
        lv = pend["level"]
        note = "\n\n이 표현은 그대로 보낼 수 없어요. 순화해서 보내거나 다시 작성해 주세요." if lv >= 2 else ""
        rv, md, rb = gr.update(visible=True), gr.update(value=f"💬 {pend['reason']}{note}"), gr.update(value=pend["rewrite"])
        bs = gr.update(value="✨ 순화해서 보내기" if lv >= 2 else "✨ 이대로 보내기")
        bo = gr.update(visible=lv < 2)  # 위해 암시 표현은 '원문 그대로 보내기' 제외
        bc = gr.update(value="✏️ 다시 작성하기" if lv >= 2 else "고치기")
    elif review:
        rv, md, rb, bs, bo, bc = gr.update(visible=False), nu, nu, nu, nu, nu
    else:
        rv = md = rb = bs = bo = bc = nu
    return (
        render(room, role),
        status_text(s),
        gr.update(**d),
        gr.update(interactive=can),
        gr.update(visible=show_confirm),
        gr.update(visible=show_ask),
        gr.update(visible=show_vote),
        rv,
        md,
        rb,
        bs,
        bo,
        bc,
        gr.update(visible=room["dragon"]),
        gr.update(visible=room["dragon_prop"] and role not in room["dragon_votes"]),
    )


# ───────────────────────── 핸들러 ─────────────────────────
def on_join(code, name, s):
    code, name = (code or "").strip(), (name or "").strip()
    if not code or not name:
        return (s, "방 코드와 닉네임을 입력해 주세요.", gr.update(), gr.update(), *NOOP)
    room = get_room(code)
    with room["lock"]:
        role = next((r for r, n in room["names"].items() if n == name), None)
        if role is None:
            free = [r for r in ("A", "B") if r not in room["names"]]
            if not free:
                return (s, "이 방은 이미 두 명이 사용 중이에요.", gr.update(), gr.update(), *NOOP)
            role = free[0]
            room["names"][role] = name
        room["seen"][role] = time.time()
        start = len(room["names"]) == 2 and room["phase"] == "lobby"
        if start:
            room["phase"], room["turn"], room["stage"] = "guided", "A", "speak"
    if start:
        post(
            room,
            "AI",
            "안녕하세요, 오늘 두 분 이야기를 옆에서 같이 들어볼 진행자예요. 두 분이 서로에게 직접 이야기하시고, "
            "저는 옆에서 듣고 정리하면서 풀리는 데 필요한 질문을 드릴게요. 어느 쪽 편도 들지 않아요. "
            "여기서 오가는 말은 두 분 모두에게 그대로 보여요.",
        )
        time.sleep(0.8)
        post(
            room,
            "AI",
            f"{nm(room, 'A')}님부터 시작해 볼게요. {nm(room, 'B')}님께 있었던 일을 본인의 관점에서 설명해 주세요. "
            "그때 어떤 마음이 들었는지도 함께 이야기해 주세요.",
        )
    s = {**new_state(), "room": code, "role": role, "name": name}
    return (s, "", gr.update(visible=False), gr.update(visible=True), *view(s))


def submit_text(room, s, text, soft, flagged=False):
    role = s["role"]
    dragon = False
    if room["dragon"]:  # 🐲 내용은 유지하고 말투만 변환 (위해 암시 표현은 앞 단계에서 이미 걸러짐)
        text, dragon = dragonize(text), True
    if room["phase"] == "free":
        post(room, role, text, soft=soft, dragon=dragon)
    else:
        with room["lock"]:
            if not (room["turn"] == role and room["stage"] == "speak"):
                return
            room["stage"] = "summarizing"
            redo = room["redo"]
            room["redo"] = False
        post(room, role, text, soft=soft, dragon=dragon)
        bg(make_summary, s["room"], role, text, redo)
    s["pending"] = None
    record_flag(room, flagged)


def on_send(text, s):
    room = ROOMS.get(s.get("room"))
    if not room or not can_speak(room, s["role"]):
        return (s, *view(s))
    role, text = s["role"], (text or "").strip()
    if not text:
        return (s, *view(s))
    if any(k in text for k in CRISIS_KW):
        post(room, "AI", CRISIS_MSG, to=role)
        return (s, *view(s, clear=True))
    a = check_draft(text, room, role)  # 상대 화면에 보이기 전에 판단
    lv = a["level"]
    # 2단계(위해 암시)는 항상 막고, 1단계는 진행자 대화 중에만 순화본을 제안(용용체 모드에서는 용용체가 대신함)
    if lv == 2 or (lv == 1 and room["phase"] == "guided" and not room["dragon"]):
        s["pending"] = {"orig": text, "level": lv, "reason": a["reason"], "rewrite": a["rewrite"]}
        return (s, *view(s, review=True))
    submit_text(room, s, text, soft=False, flagged=lv >= 1)
    return (s, *view(s, clear=True))


def on_send_soft(rewrite, s):
    room = ROOMS.get(s.get("room"))
    pend, text = s.get("pending"), (rewrite or "").strip()
    if room and pend and text:
        if text != (pend["rewrite"] or "").strip():  # 직접 고친 문장이 다시 위해 암시면 보내지 않는다
            a = check_draft(text, room, s["role"])
            if a["level"] >= 2:
                s["pending"] = {"orig": pend["orig"], "level": 2, "reason": a["reason"], "rewrite": a["rewrite"]}
                return (s, *view(s, review=True))
        submit_text(room, s, text, soft=True, flagged=True)
    return (s, *view(s, clear=True, review=True))


def on_send_orig(s):
    room = ROOMS.get(s.get("room"))
    pend = s.get("pending")
    if room and pend and pend["level"] < 2:  # 서버에서도 막는다
        submit_text(room, s, pend["orig"], soft=False, flagged=True)
    return (s, *view(s, clear=True, review=True))


def on_cancel(s):
    s["pending"] = None
    return (s, *view(s, review=True))


def on_confirm_ok(s):
    room = ROOMS.get(s.get("room"))
    if room and room["stage"] == "confirm" and room["turn"] == s["role"]:
        finish_turn(s["room"])
    return (s, *view(s))


def on_confirm_no(s):
    room = ROOMS.get(s.get("room"))
    if room:
        with room["lock"]:
            ok = (
                room["phase"] == "guided"
                and room["stage"] == "confirm"
                and room["turn"] == s["role"]
                and not room["closing"]
            )
            if ok:
                room["stage"], room["redo"] = "speak", True
                room["version"] += 1
        if ok:
            post(room, "AI", "이게 아닌가요? 그럼 어떤 부분이 다른지, 다시 한번 설명해 주시겠어요?")
    return (s, *view(s))


def _ask_ok(room, s):
    return (
        room["phase"] == "guided"
        and room["stage"] == "ask"
        and room["turn"] == s["role"]
        and not room["closing"]
    )


def on_more_yes(s):
    """'답할게요' → 이 사람이 말하는 단계로"""
    room = ROOMS.get(s.get("room"))
    if room:
        with room["lock"]:
            ok = _ask_ok(room, s)
            if ok:
                room["stage"], room["passes"], room["redo"] = "speak", 0, False
                room["version"] += 1
    return (s, *view(s))


def on_more_no(s):
    """'딱히 할 말 없어요' → 상대에게 맞춤 질문. 둘 다 연속으로 없으면 소감 + 제안"""
    room = ROOMS.get(s.get("room"))
    if room:
        me = nm(room, s["role"])
        with room["lock"]:
            ok = _ask_ok(room, s)
            go_wrap = False
            nxt = other(s["role"])
            if ok:
                room["passes"] += 1
                if room["passes"] >= 2:
                    room["stage"], go_wrap = "wrapping", True
                else:
                    room["turn"], room["stage"] = nxt, "questioning"
                room["version"] += 1
        if ok and go_wrap:
            post(room, "AI", f"{me}님도 더 하실 얘기는 없으시군요. 그럼 지금까지 들은 걸 정리해 볼게요.")
            bg(make_round_wrap, s["room"])
        elif ok:
            bg(make_question, s["room"], s["role"], nxt, "ask", True)
    return (s, *view(s))


def on_more_wrap(s):
    """질문 단계에서 '💡 이제 해결 방법 제안받기' → 바로 소감 + 제안으로"""
    room = ROOMS.get(s.get("room"))
    if room:
        me = nm(room, s["role"])
        with room["lock"]:
            ok = _ask_ok(room, s)
            if ok:
                room["stage"] = "wrapping"
                room["version"] += 1
        if ok:
            post(room, "AI", f"{me}님이 이쯤에서 해결 방법을 보고 싶으시대요. 지금까지 들은 걸 정리해 볼게요.")
            bg(make_round_wrap, s["room"])
    return (s, *view(s))


def on_vote(opt, s):
    room = ROOMS.get(s.get("room"))
    if room and room["options"] and room["phase"] == "guided" and room["stage"] == "vote":
        with room["lock"]:
            room["votes"][s["role"]] = opt
            votes, opts = dict(room["votes"]), dict(room["options"])
        post(room, "AI", f"{nm(room, s['role'])}님은 '{opts[opt]}' 쪽이 끌리시나 봐요.")
        if len(votes) == 2:
            with room["lock"]:
                room["votes"] = {}
            if votes["A"] == votes["B"]:
                with room["lock"]:
                    room["diff_note"] = ""
                post(room, "AI", f"두 분 다 '{opts[votes['A']]}' 쪽이네요. 그럼 그걸로 한번 해 봐요.")
            else:  # 합치지 않고, 서로 다른 선택 자체를 중재 정보로 쓴다
                bg(make_diff_note, s["room"], {"A": opts[votes["A"]], "B": opts[votes["B"]]})
    return (s, *view(s))


def on_continue(s):
    """'💬 중재 조금 더 이어가기' → 누른 사람이 먼저 말함"""
    room = ROOMS.get(s.get("room"))
    if room:
        with room["lock"]:
            ok = room["phase"] == "guided" and room["stage"] == "vote" and not room["closing"]
            if ok:
                room["turn"], room["stage"], room["passes"], room["redo"] = s["role"], "speak", 0, False
                room["qcount"] = max(0, MAX_QUESTIONS - 2)  # 더 이어가도 질문은 2번까지만
                room["wrap_votes"] = set()
                room["version"] += 1
        if ok:
            post(room, "AI", f"{nm(room, s['role'])}님이 중재를 조금 더 이어가고 싶으시대요. 편하게 말씀해 주세요.")
    return (s, *view(s))


def on_wrap(s):
    """'✅ 중재 마치기' → 둘 다 누르면 최종 중재 후 직접 대화"""
    room = ROOMS.get(s.get("room"))
    if not room or room["phase"] != "guided" or room["stage"] != "vote" or room["closing"]:
        return (s, *view(s))
    with room["lock"]:
        room["wrap_votes"].add(s["role"])
        both = len(room["wrap_votes"]) == 2
        if both:
            room["closing"] = True
            room["stage"] = "wrapping"
            room["version"] += 1
    if both:
        bg(make_final, s["room"])
    else:
        post(
            room,
            "AI",
            f"{nm(room, s['role'])}님은 중재를 마치고 싶으시대요. "
            f"{nm(room, other(s['role']))}님도 괜찮으시면 '✅ 중재 마치기' 버튼을 눌러 주세요.",
        )
    return (s, *view(s))


def on_dragon_yes(s):
    room = ROOMS.get(s.get("room"))
    if room:
        with room["lock"]:
            ok = room["dragon_prop"]
            both = False
            if ok:
                room["dragon_votes"][s["role"]] = True
                both = len(room["dragon_votes"]) == 2
                if both:
                    room["dragon"], room["dragon_prop"], room["dragon_votes"] = True, False, {}
                room["version"] += 1
        if ok and both:
            post(
                room,
                "AI",
                "🐲 용용체 모드를 켰어요. 평소처럼 쓰시면 말투만 용용체로 바꿔서 전달할게요. 내용은 그대로예요. "
                "위쪽 '끝내기'를 누르면 바로 평소 말투로 돌아와요.",
            )
        elif ok:
            post(room, "AI", f"{nm(room, s['role'])}님은 좋대요. {nm(room, other(s['role']))}님은 어떠세요?")
    return (s, *view(s))


def on_dragon_no(s):
    room = ROOMS.get(s.get("room"))
    if room:
        with room["lock"]:
            ok = room["dragon_prop"]
            if ok:
                room["dragon_prop"], room["dragon_votes"], room["cooldown"] = False, {}, 6
                room["version"] += 1
        if ok:
            post(room, "AI", "알겠어요. 그대로 이어가 볼게요.")
    return (s, *view(s))


def on_dragon_end(s):
    room = ROOMS.get(s.get("room"))
    if room:
        with room["lock"]:
            ok = room["dragon"]
            if ok:
                room["dragon"], room["cooldown"], room["recent_flags"] = False, 8, []
                room["version"] += 1
        if ok:
            post(room, "AI", f"{nm(room, s['role'])}님이 용용체 모드를 끝냈어요. 평소 말투로 돌아갈게요.")
    return (s, *view(s))


def on_poll(s):
    room = ROOMS.get(s.get("room"))
    if not room:
        return (s, *NOOP)
    room["seen"][s["role"]] = time.time()
    if room["phase"] == "guided" and room["stage"] == "confirm" and time.time() > room["deadline"]:
        finish_turn(s["room"])
    if room["version"] == s["seen"]:
        return (s, gr.update(), status_text(s), *NOOP[2:])
    s["seen"] = room["version"]
    return (s, *view(s))


# ───────────────────────── UI ─────────────────────────
with gr.Blocks(title="LOVE Counsellor") as demo:
    st = gr.State(new_state())
    gr.Markdown("# 💗 LOVE Counsellor\n한 번에 한 분씩 이야기하면, 진행자가 옆에서 듣고 정리해 드려요.")

    with gr.Column(visible=True) as join_col:
        room_in = gr.Textbox(label="방 코드", placeholder="두 사람이 같은 코드를 입력하세요 (예: our-room)")
        name_in = gr.Textbox(label="닉네임")
        gr.Markdown(
            "**이 챗봇은 이렇게 도와줘요**\n"
            "- 두 분이 한 번에 한 분씩 차례대로 이야기해요. 진행자(AI)는 어느 쪽 편도 들지 않고 옆에서 들어요.\n"
            "- 한 분이 말하면 진행자가 \"이렇게 들었어요\"를 사람처럼 말로 정리하고, 맞는지 말한 분께만 물어봐요.\n"
            "- 이야기를 듣고, 다음 분께 상황에 맞는 질문을 던져서 서로의 사정을 풀어가요.\n"
            "- 더 할 얘기가 없으면, 함께 해볼 만한 방법 두 가지를 제안해요.\n"
            "- 마지막엔 두 분이 직접 이야기해 볼 질문을 남기고 진행자는 물러나요.\n"
            "- 이 방의 대화는 두 분 모두에게 그대로 보여요."
        )
        join_btn = gr.Button("입장", variant="primary")
        join_msg = gr.Markdown()

    with gr.Column(visible=False) as chat_col:
        status = gr.Markdown()
        with gr.Row(visible=False) as dragon_bar:  # 용용체 모드가 켜져 있을 때만 보임
            gr.Markdown("🐲 **용용체 모드 ON** · 내용은 그대로, 말투만 용용체로 전달돼요")
            dragon_end_btn = gr.Button("끝내기", scale=0)
        chat = gr.HTML()  # 이름은 박스 위, 메시지마다 박스 하나
        with gr.Group(visible=False) as dragon_box:  # 제안이 떠 있는 동안, 아직 고르지 않은 사람에게만 보임
            gr.Markdown("🐲 **잠깐 용용체로 이야기해 볼까요?** 두 분 모두 동의하면 켜져요.")
            with gr.Row():
                dragon_yes_btn = gr.Button("🐲 용용체 모드 켜기", variant="primary")
                dragon_no_btn = gr.Button("그대로 이야기하기")
        with gr.Group(visible=False) as confirm_box:  # 말한 본인에게만 보임
            gr.Markdown("🔒 *나에게만 보여요* · **이렇게 이해한 게 맞을까요?**")
            with gr.Row():
                ok_btn = gr.Button("👍 맞아요", variant="primary")
                no_btn = gr.Button("🙅 아니요")
        with gr.Group(visible=False) as ask_box:  # 차례인 사람에게만 보임
            gr.Markdown("🔒 *나에게만 보여요* · **위 질문에 답해 주실래요?**")
            with gr.Row():
                yes_btn = gr.Button("💬 답할게요", variant="primary")
                none_btn = gr.Button("딱히 할 말 없어요")
                wrap_now_btn = gr.Button("💡 이제 해결 방법 제안받기")
        with gr.Group(visible=False) as vote_box:  # 제안이 나왔을 때만 보임
            gr.Markdown("**제안을 보고 마음 가는 쪽을 골라 주세요**")
            with gr.Row():
                o1 = gr.Button("👍 첫 번째 안")
                o2 = gr.Button("👍 두 번째 안")
            with gr.Row():
                more_btn = gr.Button("💬 중재 조금 더 이어가기")
                wrap_btn = gr.Button("✅ 중재 마치기")
            gr.Markdown("<small>두 분 모두 버튼을 누르면 최종 정리가 진행됩니다</small>")
        with gr.Row():
            draft = gr.Textbox(show_label=False, lines=3, max_lines=8, scale=6, interactive=False)
            send_btn = gr.Button("보내기", variant="primary", scale=1, interactive=False)
        with gr.Group(visible=False) as review:
            review_md = gr.Markdown()
            rewrite_box = gr.Textbox(label="이렇게 보내볼까요? (수정 가능)", lines=3)
            with gr.Row():
                b_soft = gr.Button("✨ 이대로 보내기", variant="primary")
                b_orig = gr.Button("원문 그대로 보내기")
                b_cancel = gr.Button("고치기")

    VIEW_OUT = [chat, status, draft, send_btn, confirm_box, ask_box, vote_box, review, review_md, rewrite_box,
                b_soft, b_orig, b_cancel, dragon_bar, dragon_box]
    OUT = [st] + VIEW_OUT

    join_btn.click(on_join, [room_in, name_in, st], [st, join_msg, join_col, chat_col] + VIEW_OUT)
    send_btn.click(on_send, [draft, st], OUT, concurrency_limit=8)
    b_soft.click(on_send_soft, [rewrite_box, st], OUT, concurrency_limit=8)
    b_orig.click(on_send_orig, [st], OUT, concurrency_limit=8)
    b_cancel.click(on_cancel, [st], OUT)
    ok_btn.click(on_confirm_ok, [st], OUT)
    no_btn.click(on_confirm_no, [st], OUT)
    yes_btn.click(on_more_yes, [st], OUT)
    none_btn.click(on_more_no, [st], OUT)
    wrap_now_btn.click(on_more_wrap, [st], OUT)
    o1.click(lambda s: on_vote("1", s), [st], OUT)
    o2.click(lambda s: on_vote("2", s), [st], OUT)
    more_btn.click(on_continue, [st], OUT)
    wrap_btn.click(on_wrap, [st], OUT)
    dragon_yes_btn.click(on_dragon_yes, [st], OUT)
    dragon_no_btn.click(on_dragon_no, [st], OUT)
    dragon_end_btn.click(on_dragon_end, [st], OUT)
    gr.Timer(2).tick(on_poll, [st], OUT, show_progress="hidden")

if __name__ == "__main__":
    q = demo.queue(default_concurrency_limit=8)
    if IN_COLAB:
        q.launch(share=True, debug=True)  # 출력되는 public URL을 두 사람이 각각 열기
    else:
        q.launch(server_name="0.0.0.0", server_port=7860)
