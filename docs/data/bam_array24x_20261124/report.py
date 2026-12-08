"""Build the Korean calibration report once both 24x simulation results are verified."""
from compare import HERE, comparisons, ratios, plot, write


def render(rows, scaling):
    cells = {(row["scale"], row["ssds"]): row for row in rows}
    delta = {
        n: abs(cells[(24, n)]["error_pct"]) - abs(cells[(1, n)]["error_pct"])
        for n in (1, 4)
    }
    text = [
        "# 원본 BaM array 24배 입력의 실행시간 오차",
        "",
        "A100 GPU 2와 GPU 상주 SSD 에뮬레이터의 원본 커널 시간을 simhost에서 실행한 GPU-init-Storage-sim과 비교했다. "
        "1배 조건은 같은 측정 세션의 GPU 2 반복과 직전 검증을 마친 동일 모델의 사이클을 사용했다.",
        "",
        "| 조회 규모 | SSD | A100 에뮬레이터 ms | 채택 반복 범위 ms | 반복 수 | GPU-init-Storage-sim ms | 모델 사이클 | 오차 |",
        "|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        text.append(
            f"| {r['scale']}배 | {r['ssds']} | {r['gpu_kernel_us']/1000:.4f} | "
            f"{r['gpu_kept_min_us']/1000:.4f}–{r['gpu_kept_max_us']/1000:.4f} | {r['gpu_kept']} | "
            f"{r['model_us']/1000:.4f} | {r['model_cycles']:,} | {r['error_pct']:+.2f}% |"
        )
    text += [
        "",
        "실측은 CUPTI가 기록한 응용 커널 시작부터 종료까지의 중앙값이다. "
        "콜드 스타트와 예열 실행을 제외하고 동일 조건의 커널 시간에 Tukey 1.5 × IQR을 적용했다. "
        "모델 시간은 전체 응용 커널 사이클을 1.41 GHz로 환산했다. "
        "부호 있는 오차는 100 × (모델 시간 / 실측 중앙값 − 1)이다. [개별 실측](native/runs.csv) · [원본 모델 집계](simulator/results.csv)",
        "",
        "## 크기에 따른 변화",
        "",
    ]
    for n in (1, 4):
        change = "커졌다" if delta[n] > 0 else "줄었다" if delta[n] < 0 else "같았다"
        text.append(
            f"- SSD {n}개에서 절대 오차는 {abs(cells[(1,n)]['error_pct']):.2f}%에서 "
            f"{abs(cells[(24,n)]['error_pct']):.2f}%로 {abs(delta[n]):.2f}%p {change}. "
            f"규모를 키웠을 때 실행시간은 실측 {cells[(24,n)]['gpu_kernel_us']/cells[(1,n)]['gpu_kernel_us']:.2f}배, "
            f"모델 {cells[(24,n)]['model_us']/cells[(1,n)]['model_us']:.2f}배가 됐다."
        )
    for scale in (1, 24):
        text.append(
            f"- {scale}배 입력에서 SSD 1개를 4개로 늘린 속도비는 실측 "
            f"{cells[(scale,1)]['gpu_kernel_us']/cells[(scale,4)]['gpu_kernel_us']:.2f}배, 모델 "
            f"{cells[(scale,1)]['model_cycles']/cells[(scale,4)]['model_cycles']:.2f}배다."
        )
    text += [
        "",
        "한 스레드가 정해진 임의 인덱스를 한 번 읽도록 두고 스레드 수를 4,096→98,304개, "
        "uint64 데이터 범위를 131,072→3,145,728개(1→24 MiB)로 늘렸다. 64스레드 CTA는 64→1,536개, "
        "요청한 고유 4 KiB 페이지 수는 256→6,144개다. 데이터 대비 캐시 용량은 25%→1.04%로 줄었다. "
        "이번 결과는 입력과 동시 요청 수가 함께 커지는 실제 실행 조건을 비교한다. 캐시 비율이나 병렬도 각각의 독립 효과를 구하려면 별도 대조가 필요하다. "
        "[실행 인자](protocol.json) · [실제 H2D 입력 검증](input_audit.json)",
        "",
        "## 실제 실행한 작업",
        "",
        "| 규모 | SSD | GPU 2 / 모델 4 KiB 읽기 | GPU 2 / 모델 전체 명령 | GPU 2 / 모델 슬롯 검사 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        text.append(
            f"| {r['scale']}배 | {r['ssds']} | {r['gpu_primary_4k']:,.0f} / {r['model_primary_4k']:,} | "
            f"{r['gpu_completed']:,.0f} / {r['model_completed']:,} | "
            f"{r['gpu_slot_attempts']:,.0f} / {r['model_slot_attempts']:,} |"
        )
    text += [
        "",
        "GPU 2 건수는 같은 채택 반복의 중앙값이다. 기본 4 KiB 페이지 읽기에 순서 보장용 512 B 읽기가 추가된다. "
        "원본은 최종 데이터 벡터를 내보내지 않으며 컴파일러가 최종 payload load를 제거한다. "
        "검증에는 실제 인덱스 배열, 커널 그리드와 종료, NVMe 명령 및 전송 바이트를 사용했다. "
        "SSD는 GPU 상주 에뮬레이터의 컨트롤러다. 통계 atomic은 껐고 페이지·슬롯과 큐를 보호하는 atomic은 실행했다. "
        "[전체 비교 CSV](comparison.csv) · [크기 및 SSD 속도비](scaling.csv)",
        "",
        "첫 명령 fetch부터 마지막 완료 게시까지의 시간과, 그 안에서 모든 컨트롤러를 합쳐 fetch 후 미완료인 명령이 하나도 없던 시간을 계산했다. "
        "빈 구간에는 GPU의 다음 명령 준비와 에뮬레이터의 큐 방문 지연이 함께 들어갈 수 있다.",
        "",
        "| 규모 | SSD | GPU 2 / 모델 전체 명령 구간(ms) | GPU 2 / 모델 미완료 명령 0건인 시간(ms) |",
        "|---:|---:|---:|---:|",
    ]
    def ms(value):
        return "미관측" if value is None else f"{value/1000:.3f}"
    for r in rows:
        text.append(
            f"| {r['scale']}배 | {r['ssds']} | {ms(r['gpu_fetch_post_span_us'])} / {ms(r['model_fetch_post_span_us'])} | "
            f"{ms(r['gpu_no_live_command_us'])} / {ms(r['model_no_live_command_us'])} |"
        )
    text += [
        "",
        "첫 4 KiB 읽기의 완료 게시에서 128·256·512·1,024·2,048·4,096·6,144번째 4 KiB 완료 게시까지 걸린 시간도 "
        "동일한 기준으로 비교했다. 512 B 보조 읽기는 순번에서 제외하며, 그 읽기와 경합한 시간은 경과시간에 포함된다. "
        "[완료 순번별 시간과 오차](io_milestones.csv)",
        "",
        "![원본 array의 1배와 24배 실행시간. 막대는 중앙값, 실측 오차 막대는 채택 반복 전체 범위.](timing.png)",
        "",
    ]
    return "\n".join(text)


if __name__ == "__main__":
    rows = comparisons()
    scaling = ratios(rows)
    write(HERE / "comparison.csv", rows)
    write(HERE / "scaling.csv", scaling)
    plot(rows)
    (HERE / "REPORT.ko.md").write_text(render(rows, scaling))
