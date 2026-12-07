"""보고서용 탐색적 분석(EDA)과 보조 점검 수치.

입력: data/processed/postings.csv (preprocess.py 결과)
출력: results/eda/eda_by_group.csv, results/eda/summary.txt
실행: python tools/eda.py  (프로젝트 루트에서)
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path("results/eda")
OUT.mkdir(parents=True, exist_ok=True)
GROUPS = ["백엔드/서버개발", "프론트엔드", "인프라", "데이터엔지니어"]
lines = []


def say(s=""):
    print(s)
    lines.append(s)


df = pd.read_csv("data/processed/postings.csv")
for c in ["duties", "reqs", "prefs", "tokens", "tech_all"]:
    df[c] = df[c].fillna("")
df["body_len"] = df["duties"].str.len() + df["reqs"].str.len() + df["prefs"].str.len()
df["n_tokens"] = df["tokens"].str.split().str.len()
df["n_tech"] = df["tech_all"].map(lambda s: len([t for t in s.split("|") if t]))
df["group"] = df["label_ko"].where(~df["is_boundary"], "풀스택(경계)")

# 1. 직군별 기술 통계 (분석에 쓴 330건)
rows = []
for g in GROUPS + ["풀스택(경계)"]:
    s = df[df["group"] == g]
    band = s["exp_band"].value_counts()
    rows.append({
        "직군": g, "공고": len(s),
        "점핏": int((s["source"] == "jumpit").sum()), "사람인": int((s["source"] == "saramin").sum()),
        "신입·주니어": int(band.get("신입·주니어", 0)), "미들": int(band.get("미들", 0)),
        "시니어": int(band.get("시니어", 0)), "경력 미상": int(band.get("미상", 0)),
        "본문 길이 중앙값(자)": int(s["body_len"].median()),
        "토큰 수 중앙값": int(s["n_tokens"].median()),
        "기술 용어 수 중앙값": int(s["n_tech"].median()),
        "우대사항 없음": int((s["prefs"].str.strip() == "").sum()),
    })
eda = pd.DataFrame(rows)
eda.to_csv(OUT / "eda_by_group.csv", index=False, encoding="utf-8-sig")
say("[1] 직군별 기술 통계 (330건)")
say(eda.to_string(index=False))
say(f"\n전체 본문 길이 중앙값 {int(df.body_len.median())}자, 토큰 {int(df.n_tokens.median())}개, "
    f"기술 용어 {int(df.n_tech.median())}개")
say("출처별 본문 길이 중앙값: " + str(df.groupby("source").body_len.median().astype(int).to_dict()))
say("섹션이 빈 공고: " + str({c: int((df[c].str.strip() == "").sum()) for c in ["duties", "reqs", "prefs"]}))
say("기술 용어가 하나도 없는 공고: " + str(int((df.n_tech == 0).sum())))

# 2. 질문 1·2 분석 표본(풀스택 제외, 유사 공고 그룹 대표)의 신입·주니어 구성
q = df[(~df["is_boundary"]) & (df["is_rep"])]
jr = q[q["exp_band"] == "신입·주니어"]
say(f"\n[2] 질문 1·2 표본 {len(q)}건 중 신입·주니어 {len(jr)}건의 최소 요구 경력")
say("  " + str(jr["min_career"].fillna(-1).astype(int).value_counts().sort_index().to_dict())
    + "  (-1 = 연차 표기 없음)")
say(f"  신입 지원 가능(신입·경력무관 표기) {int(jr['newcomer'].fillna(False).astype(bool).sum())}건")

# 3. 출처별 제목에 직군명이 들어간 비율 (라벨이 제목 규칙에 얼마나 기대는지)
role = re.compile(r"백엔드|백앤드|back-?end|서버|server|프론트|front|퍼블리|웹 ?개발|인프라|infra|devops|sre|"
                  r"클라우드|cloud|네트워크|시스템 ?엔지니어|데이터 ?엔지니어|data ?engineer|데이터|빅데이터|etl", re.I)
k = df[~df["is_boundary"]]
say("\n[3] 직군 공고 중 제목에 직군·직무 단어가 있는 비율(출처별): "
    + str(k.groupby("source")["title"].apply(lambda s: round(100 * s.str.contains(role).mean(), 1)).to_dict()))

(OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
print(f"\n저장 위치: {OUT}")
