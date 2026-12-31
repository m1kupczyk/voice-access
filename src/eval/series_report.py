"""Public files of the series analysis: Polish tables (md, docx), figures (PNG, PDF), privacy check.

Everything is rendered from the public metrics, so a result withheld there cannot appear here.
"""

from __future__ import annotations

import csv
import json
import re
import zipfile
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.data.own import MAIN_CONDITION

VERDICT_PL = {"met": "spełnione", "not_demonstrated": "nie wykazano", "not_met": "niespełnione",
              "not_assessed": "nie oceniano"}
WITHHELD_PL = "niepublikowane (za mała grupa)"
NONE = "–"
DEVICE_PL = {"bt_speaker": "głośnik Bluetooth", "phone": "telefon", "tablet": "tablet"}
CRITERION_PL = {
    "WN-01": "FAR offline", "WN-02": "FAR na żywo", "WN-03": "FRR offline", "WN-04": "FRR na żywo",
    "WN-05": "APCER offline, najgorsze urządzenie", "WN-06": "APCER, bieżące wyzwanie",
    "WN-07": "Ataki wpuszczone, bieżące wyzwanie", "WN-08": "BPCER offline",
    "WN-09": "Próby dłuższe niż 5 s"}
MEASURE_PL = {
    "far_offline": "FAR offline, bez detektora", "far_offline_with_cm": "FAR offline, z detektorem",
    "far_offline_speaker_only": "FAR offline, sam wynik mówcy", "frr_offline": "FRR offline",
    "frr_offline_speaker_only": "FRR offline, sam wynik mówcy", "bpcer_offline": "BPCER offline",
    "far_live": "FAR na żywo", "frr_live": "FRR na żywo",
    "wrong_digits_accepted": "Przyjęte próby z błędnymi cyframi",
    "apcer_replay_old": "APCER, stare nagranie na żywo",
    "accepted_replay_old": "Ataki wpuszczone, stare nagranie",
    "apcer_replay_challenge": "APCER, bieżące wyzwanie",
    "accepted_replay_challenge": "Ataki wpuszczone, bieżące wyzwanie",
    "slow_attempts": "Próby dłuższe niż 5 s"}
REASON_PL = {
    "expired": "wygasłe wyzwanie", "no_audio": "brak głosu", "wrong_setup": "złe ustawienie próby",
    "interruption": "zakłócenie z zewnątrz", "technical": "błąd techniczny",
    "refused_before_scoring": "odrzucona przed oceną", "other_account": "inne konto",
    "speech_too_short": "za mało mowy", "too_quiet": "za cicho", "clipping": "przesterowanie",
    "noisy": "za duży szum", "mixed_voices": "różne głosy", "undecodable": "nie da się odczytać"}
BLOCK_PL = {"genuine": "właściciel", "wrong_digits": "błędne cyfry", "impostor": "podszywanie się",
            "replay_old": "stare nagranie", "replay_challenge": "bieżące wyzwanie"}
CLIP_PL = {"free": "swobodna mowa", "digits": "cyfry", "replay": "odtworzenia",
           "main": "warunek główny", "other_mic": "inny mikrofon", "other_room": "inny pokój"}
TIME_PL = {
    "latency_s": "Praca serwera razem", "receive_s": "– odbiór", "decode_s": "– dekodowanie",
    "wait_s": "– oczekiwanie", "cm_s": "– detektor", "asr_s": "– rozpoznanie cyfr",
    "speaker_s": "– wynik mówcy", "recording_s": "Nagranie (przeglądarka)",
    "request_s": "Żądanie (przeglądarka)", "stop_to_decision_s": "Od końca nagrania do wyniku",
    "click_to_decision_s": "Od kliknięcia do wyniku"}


@dataclass
class Table:
    """One table with ready texts; the first column is left-aligned, the rest right-aligned."""

    caption: str
    header: list[str]
    rows: list[list[str]]
    notes: list[str] = field(default_factory=list)
    text_columns: tuple[int, ...] = (0,)
    min_chars: dict[int, int] = field(default_factory=dict)   # docx: column -> least width in characters


# numbers

def num(x: float | None, decimals: int) -> str:
    return NONE if x is None else f"{x:.{decimals}f}".replace(".", ",")


def pct(x: float | None, decimals: int = 2) -> str:
    return NONE if x is None else f"{num(100 * x, decimals)}%"


def measure_name(key: str) -> str:
    """Polish name of a measure key such as `apcer_offline/phone/20`."""
    if key.startswith("apcer_offline/"):
        _, dev, *cm = key.split("/")
        return f"APCER offline, {DEVICE_PL.get(dev, dev)}" + (f", {cm[0]} cm" if cm else "")
    return MEASURE_PL[key]


def clip_name(key: str) -> str:
    """Polish name of a clip group such as `replay/main/phone/20`."""
    return " ".join(f"{p} cm" if p.isdigit() else {**CLIP_PL, **DEVICE_PL}.get(p, p)
                    for p in key.split("/"))


def _hidden(b: Any) -> bool:
    return isinstance(b, Mapping) and b.get("published") is False


def _rate_cells(b: Mapping[str, Any], bounds: bool) -> list[str]:
    """errors/trials, rate, [upper bound,] exact interval that assumes independence."""
    if _hidden(b):
        return [WITHHELD_PL, NONE, *([NONE] if bounds else []), NONE]
    if not b["n"]:
        return ["brak prób", NONE, *([NONE] if bounds else []), NONE]
    lo, hi = b["ci_if_independent"]
    return [f"{b['k']}/{b['n']}", pct(b["rate"]), *([pct(b.get("upper"))] if bounds else []),
            f"{pct(lo)} – {pct(hi)}"]


# tables

def _criteria(m: Mapping[str, Any]) -> list[Table]:
    rows, how = [], []
    for cid, r in m["criteria"].items():
        name, limit = f"{cid} {CRITERION_PL[cid]}", f"≤ {pct(r['limit'], 0)}"
        if _hidden(r):
            rows.append([name, limit, WITHHELD_PL, NONE, NONE, NONE])
            continue
        if r.get("worst_device"):
            name += f" ({DEVICE_PL[r['worst_device']]})"
        n = r["n"]
        rows.append([name, limit, f"{r['k']}/{n}" if n else "brak prób", pct(r["rate"]),
                     pct(r["upper"]), VERDICT_PL[r["verdict"]]])
        if r["upper"] is not None:
            how.append([cid, str(r["n_speakers"]),
                        str(r["n_speakers_with_error"]), pct(r["upper_primary"]),
                        pct(r["upper_bootstrap"]),
                        *(pct(v) for v in r["upper_by_assumed_icc"].values())])
    iccs = next((list(r["upper_by_assumed_icc"]) for r in m["criteria"].values()
                 if r.get("upper") is not None), [])
    conf = pct(m["confidence"], 0)
    out = [Table("Ocena wymagań niefunkcjonalnych, nowi mówcy",
                 ["Wymaganie", "Próg", "Błędy/próby", "Wynik", "Górna granica", "Ocena"], rows,
                 [(f"Górna granica: jednostronna {conf}, większa z dokładnej na efektywnej liczbie prób i "
                  "z bootstrapu dwupoziomowego."),
                  "„Nie wykazano” nie oznacza spełnienia: w progu mieści się tylko wynik punktowy."],
                 (0, 5))]
    if how:
        out.append(Table("Składniki górnych granic", [
            "Wymaganie", "Osoby", "Osoby z błędem", "Granica dokładna", "Bootstrap",
            *(f"r = {i.replace('.', ',')}" for i in iccs)], how,
            [("Granica dokładna: korelacja max(0,1; oszacowanie z danych). Ostatnie kolumny: ta sama "
             "granica przy założonej korelacji r."),
             "Bootstrapu nie liczy się przy zerze błędów."]))
    return out


def _measures(m: Mapping[str, Any]) -> list[Table]:
    note = "Przedział 95% dokładny, zakłada niezależność prób, więc jest zbyt wąski."
    out = [Table("Wszystkie miary, nowi mówcy",
                 ["Miara", "Błędy/próby", "Wynik", "Górna granica", "Przedział 95%"],
                 [[measure_name(k), *_rate_cells(b, True)] for k, b in m["main"].items()],
                 [note, "APCER i „wpuszczone”: odsetek przyjętych ataków. Średniej z urządzeń się nie podaje."])]
    if m["people"]["author_included"]:
        out.append(Table("Wyniki autora pracy (spk01), osobno",
                         ["Miara", "Błędy/próby", "Wynik", "Przedział 95%"],
                         [[measure_name(k), *_rate_cells(b, False)] for k, b in m["author"].items()],
                         [note, ("Detektor uczył się na jego głosie, mikrofonie i pokoju. Bez ocen: to jedna "
                          "osoba. Publikacja za jego zgodą.")]))
    rows = [[f"{who}{measure_name(k)}", *_rate_cells(a, False)[:2], *_rate_cells(b, False)[:2]]
            for who, with_, without in (("", m["main"], m["without_exclusions"]),
                                        ("spk01: ", m["author"], m["author_without_exclusions"]))
            for k, b in without.items() if (a := with_[k]) and not (who and not b.get("n"))]
    out.append(Table("Wyniki na żywo z wykluczeniami i bez nich",
                     ["Miara", "Z wykluczeniami", "Wynik", "Bez wykluczeń", "Wynik"], rows,
                     [("O ocenie decyduje wynik z wykluczeniami. Bez wykluczeń próba odrzucona przed oceną jest "
                      "odmową dostępu.")]))
    if "without_failed_enrollments" in m:
        out.append(Table("Wyniki offline bez osób z nieudaną rejestracją",
                         ["Miara", "Błędy/próby", "Wynik", "Górna granica", "Przedział 95%"],
                         [[measure_name(k), *_rate_cells(b, True)]
                          for k, b in m["without_failed_enrollments"].items()], [note]))
    return out


def _groups(m: Mapping[str, Any]) -> list[Table]:
    d, out = m["day_type"], []
    out.append(Table("Sesje z tego samego dnia i z różnych dni, nowi mówcy",
                     ["Miara", "Ten sam dzień", "Wynik", "Różne dni", "Wynik"],
                     [[measure_name(k), *_rate_cells(d["same_day"][k], False)[:2],
                       *_rate_cells(d["different_day"][k], False)[:2]] for k in d["same_day"]],
                     ["Tylko opis: osób jest za mało, żeby twierdzić, że wyniki się różnią."]))
    rows = []
    for k, b in m["extra_condition"].items():
        if _hidden(b):
            rows.append([measure_name(k), WITHHELD_PL, NONE, NONE, NONE])
            continue
        other = next(c for c in b if c != MAIN_CONDITION)
        rows.append([measure_name(k), *_rate_cells(b[other], False)[:2],
                     *_rate_cells(b[MAIN_CONDITION], False)[:2]])
    out.append(Table("Inny mikrofon i warunek główny, te same osoby",
                     ["Miara", "Inny mikrofon", "Wynik", "Warunek główny", "Wynik"], rows,
                     ["Tylko opis, bez ocen."]))
    return out


def _counts(m: Mapping[str, Any]) -> list[Table]:
    def reasons(c: Mapping[str, int]) -> str:
        return ", ".join(f"{REASON_PL.get(k, k)}: {v}" for k, v in c.items()) or "0"

    out = []
    pairs = [("nowi mówcy", m["enrollment"]), ("spk01", m.get("author_enrollment"))]
    rows = []
    for who, e in pairs:
        if e is None or (not _hidden(e) and not e["n_people"]):
            continue
        if _hidden(e):
            rows.append([who, WITHHELD_PL, NONE, NONE, NONE])
            continue
        ci = e.get("failure_rate")
        rows.append([who, f"{e['n_failed']}/{e['n_people']}",
                     f"{pct(ci['ci'][0])} – {pct(ci['ci'][1])}" if ci else NONE,
                     f"{e['n_rejected']}/{e['n_recordings']}", reasons(e["reasons"]) if e["reasons"] else NONE])
    out.append(Table("Nieudane rejestracje", ["Osoby", "Bez wzorca", "Przedział 95%",
                                              "Odrzucone nagrania", "Powody"], rows,
                     ["Bez wzorca po 3 nagraniach / osoby, które próbowały. Nagrań bez głosu się nie liczy."],
                     (0, 4)))
    rows = []
    for who, e, lost, days in (
            ("nowi mówcy", m["exclusions"], m["missing"], m["replay_days"]),
            ("spk01", m["author_exclusions"], m["author_missing"], m["author_replay_days"])):
        if _hidden(e):
            rows.append([who, "wszystko", WITHHELD_PL])
            continue
        rows += [[who, "Próby w dzienniku / w analizie",
                  f"{e['n_logged_attempts']} / {e['n_analysed']}"],
                 [who, "Wykluczone przez operatora w porę", reasons(e["by_operator_in_time"])],
                 [who, "Wykluczone mimo spóźnionego wpisu (dane z bazy)",
                  reasons(e["by_database_facts"])],
                 [who, "Spóźnione, zostały w analizie", reasons(e["late_and_kept"])],
                 [who, "Wpisy bez numeru próby", reasons(e["log_entries_without_attempt"])]]
        if not _hidden(lost):
            clips = ", ".join(f"{clip_name(k)}: {v}" for k, v in lost["clips"].items()) or "0"
            att = ", ".join(f"{BLOCK_PL[k]}: {v}" for k, v in lost["live_attempts"].items()) or "0"
            rows += [[who, "Brakujące klipy", clips], [who, "Klipy cyfr i odtworzeń bez głosu",
                                                      str(lost["digit_clips_without_voice"])],
                     [who, "Brakujące ważne próby na żywo", att]]
        rows.append([who, "Odtworzenia nagrane innego dnia niż źródło",
                     WITHHELD_PL if _hidden(days) else
                     f"{days['n_other_day']} z {days['n_replays']}"])
    out.append(Table("Wykluczenia i braki", ["Osoby", "Rodzaj", "Liczba"], rows,
                     [("Mimo spóźnionego wpisu wyklucza się tylko próby odrzucone przed oceną i próby na inne konto. "
                      "Wynik próby nigdy nie jest powodem."),
                      "Odtworzenia z innego dnia są w analizie; ich liczba to opis, bez oceny."],
                     (0, 1, 2)))
    return out


def _times(m: Mapping[str, Any]) -> list[Table]:
    out = []
    for who, t in (("nowi mówcy", m["times"]), ("spk01", m.get("author_times"))):
        if t is None or _hidden(t) or not t["all"]["n_scored"]:
            continue
        rows = []
        for scope, label in (("all", ""), ("genuine", ", właściciel"), ("replay", ", odtworzenia")):
            keys = (TIME_PL if scope == "all" else ("click_to_decision_s",))
            for k in keys:
                if scope == "all" and k == "click_to_decision_s":
                    continue                      # mixes speaking with the operator's playback
                s = t[scope]["server"].get(k) or t[scope]["browser"][k]
                rows.append([TIME_PL[k] + label, str(s["n"]), num(s["median"], 2), num(s["p95"], 2),
                             num(s["max"], 2)])
        f = t["first_after_start"]
        rows.append(["Pierwsza próba po starcie serwera", str(f["n"]), num(f["median_s"], 2), NONE,
                     num(f["max_s"], 2)])
        out.append(Table(f"Czasy w sekundach, {who}", ["Czas", "Próby", "Mediana", "p95", "Maksimum"],
                         rows, [(f"Próby dłuższe niż 5 s: {t['n_slower_than_limit']}. Bez czasów z "
                                f"przeglądarki: {t['all']['n_without_browser_times']}. Pierwsze próby po starcie "
                                "serwera są tylko w ostatnim wierszu."),
                                "Przy odtworzeniach czas od kliknięcia obejmuje pracę operatora."]))
    return out


def _sweep(m: Mapping[str, Any]) -> list[Table]:
    s = m["threshold_sweep"]
    if _hidden(s) or not s["n_genuine"]:
        return []
    keys = ("far_offline", "frr_offline", "far_offline_speaker_only", "frr_offline_speaker_only")
    rows = [[num(r["threshold"], 4) + " (zamrożony)" if r["frozen"] else num(r["threshold"], 2),
             *(pct(r[k]) for k in keys)] for r in s["rows"]]
    return [Table("FAR i FRR w zależności od progu mówcy, nowi mówcy, offline",
                  ["Próg", "FAR", "FRR", "FAR, sam mówca", "FRR, sam mówca"], rows,
                  [("FAR: mówca i cyfry, bez detektora. FRR: cały system z detektorem. „Sam mówca”: tylko "
                   f"wynik mówcy. EER samego wyniku mówcy: {pct(s['eer_speaker_score'])}."),
                   (f"Próby: {s['n_impostor']} cudzych i {s['n_genuine']} własnych. To opis zależności; progu "
                   "się na tej podstawie nie wybiera.")])]


def build_tables(m: Mapping[str, Any]) -> list[Table]:
    """All tables of the report, in the order of the plan."""
    return [*_criteria(m), *_measures(m), *_groups(m), *_counts(m), *_times(m), *_sweep(m)]


def render_md(title: str, intro: Iterable[str], tables: Sequence[Table]) -> str:
    out = [f"# {title}", "", *(x for line in intro for x in (line, ""))]
    for i, t in enumerate(tables, 1):
        align = ["---" if c in t.text_columns else "---:" for c in range(len(t.header))]
        out += [f"**Tabela {i}. {t.caption}**", "", "| " + " | ".join(t.header) + " |",
                "|" + "|".join(align) + "|", *("| " + " | ".join(r) + " |" for r in t.rows), "",
                *(x for n in t.notes for x in (n, ""))]
    return "\n".join(out).rstrip() + "\n"


def column_chars(rows: Sequence[Sequence[str]], c: Mapping[str, Any],
                 min_chars: Mapping[int, int] | None = None) -> list[float]:
    """Relative column widths: the longest word fits (up to a limit), the rest goes by text length."""
    pad, line = int(c["column_padding_chars"]), int(c["line_chars"])
    cols = list(zip(*rows))
    need = [min(max(len(w) for x in col for w in x.split() or [""]), int(c["max_word_chars"]))
            for col in cols]
    need = [(min_chars or {}).get(k, n) + pad for k, n in enumerate(need)]
    want = [min(max(map(len, col)), int(c["max_column_chars"])) + pad for col in cols]
    more = [max(w - n, 0) for w, n in zip(want, need)]
    spare = max(line - sum(need), 0) / max(sum(more), 1)
    return [n + spare * m for n, m in zip(need, more)]


def render_docx(tables: Sequence[Table], path: Path, c: Mapping[str, Any]) -> None:
    """Word tables for the thesis: caption above, header repeated on each page, notes below.

    The last row stays on the page of the notes. Markdown code marks are left out.
    """
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.shared import Cm, Pt

    from src.eval.thesis_tables import _seq_caption

    pt, note_pt = float(c["font_pt"]), float(c["note_font_pt"])
    doc = Document()
    doc.core_properties.author = doc.core_properties.comments = ""
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.5)
    for i, t in enumerate(tables, 1):
        _seq_caption(doc, "Tabela", i, t.caption, pt)
        table = doc.add_table(rows=1 + len(t.rows), cols=len(t.header))
        table.style = c["table_style"]
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        lengths = column_chars([t.header, *t.rows], c, t.min_chars)
        width = sec.page_width - sec.left_margin - sec.right_margin
        for col, n in zip(table.columns, lengths):   # the grid as well: not every program reads cells
            col.width = int(width * n / sum(lengths))
        for r, cells in enumerate([t.header, *t.rows]):
            row = table.rows[r]
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for k, text in enumerate(cells):
                row.cells[k].width = int(width * lengths[k] / sum(lengths))
                para = row.cells[k].paragraphs[0]
                para.paragraph_format.space_after = Pt(0)
                para.paragraph_format.keep_with_next = bool(t.notes) and r == len(t.rows)
                if k not in t.text_columns:
                    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                run = para.add_run(text.strip().replace("`", ""))
                run.font.size, run.bold = Pt(pt), r == 0
        table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for k, n in enumerate(t.notes, 1):
            para = doc.add_paragraph()
            para.paragraph_format.space_after = Pt(note_pt if k == len(t.notes) else 0)
            para.paragraph_format.keep_with_next = k < len(t.notes)
            para.add_run(n.replace("`", "")).font.size = Pt(note_pt)
    doc.save(str(path))


# figures

BLUE, INK, GRID = "#257de0", "#191919", "0.88"
SWEEP_PL = {"FAR": "mówca i cyfry, bez detektora", "FRR": "cały system"}


def _axes(cfg: Mapping[str, Any], height: float | None = None) -> tuple[Any, Any]:
    import matplotlib.pyplot as plt

    w, h = cfg["figsize_in"]
    fig, ax = plt.subplots(figsize=(w, height or h), layout="constrained")  # text stays inside
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    return fig, ax


def plot_sweep(m: Mapping[str, Any], stem: Path, cfg: Mapping[str, Any]) -> bool:
    """FAR and FRR against the speaker threshold, with the frozen threshold marked.

    Black and white: solid and dashed line, each named next to it. False if there is nothing to draw.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    from src.eval.plots import _rc, save_figure

    rows = [r for r in m["threshold_sweep"]["rows"]
            if r["far_offline"] is not None and r["frr_offline"] is not None]
    if not rows:
        return False
    x = [r["threshold"] for r in rows]
    frozen = m["speaker_threshold"]
    with plt.rc_context(_rc(cfg)):
        fig, ax = _axes(cfg)
        ax.axvline(frozen, color="black", ls=":", lw=1.2)
        ax.annotate(f"próg zamrożony {num(frozen, 3)}", (frozen, 1), (0, 2),
                    xycoords=("data", "axes fraction"), textcoords="offset points",
                    ha="center", va="bottom")
        for name, key, ls, end in (("FAR", "far_offline", "-", x[0]),
                                   ("FRR", "frr_offline", (0, (5, 2)), x[-1])):
            y = [100 * r[key] for r in rows]
            ax.plot(x, y, color="black", ls=ls, label=f"{name} ({SWEEP_PL[name]})")
            # the name interrupts its line, halfway between the frozen threshold and the end
            i = min(range(len(x)), key=lambda k, at=(frozen + end) / 2: abs(x[k] - at))
            ax.annotate(name, (x[i], y[i]), ha="center", va="center", weight="bold",
                        bbox={"fc": "white", "ec": "none", "pad": 1.5})
        ax.set(xlim=(x[0], x[-1]), ylim=(0, None), xlabel="Próg wyniku mówcy (cosinus)",
               ylabel="Odsetek błędów (%)")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 1)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.06), ncols=2,
                  handlelength=3)
        save_figure(fig, stem, dict(cfg))
    return True


def plot_criteria(m: Mapping[str, Any], stem: Path, cfg: Mapping[str, Any]) -> bool:
    """Rate, upper bound and limit per requirement, with the verdict written next to it.

    False if there is nothing to draw.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    from src.eval.plots import _rc, save_figure

    rows = [(c, r) for c, r in m["criteria"].items() if r.get("upper") is not None]
    if not rows:
        return False
    with plt.rc_context(_rc(cfg)):
        fig, ax = _axes(cfg, 0.9 + 0.36 * len(rows))
        top = 100 * max(max(r["upper"], r["limit"], r["rate"]) for _, r in rows)
        for i, (_, r) in enumerate(rows):
            lo, hi, lim = 100 * r["rate"], 100 * r["upper"], 100 * r["limit"]
            ax.plot([lo, hi], [i, i], color=BLUE, lw=2, solid_capstyle="butt",
                    label="do górnej granicy" if i == 0 else None)
            ax.plot(lo, i, "o", color=BLUE, ms=7, mec="white", mew=1, clip_on=False, zorder=5,
                    label="wynik" if i == 0 else None)
            ax.plot([lim, lim], [i - 0.32, i + 0.32], color=INK, lw=2,
                    label="próg" if i == 0 else None)
        ax.set_yticks(range(len(rows)), [f"{c} {CRITERION_PL[c]}" for c, _ in rows])
        ax.set(xlim=(0, top * 1.02), ylim=(len(rows) - 0.5, -0.5), xlabel="Odsetek (%)")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        ax.tick_params(axis="y", length=0)
        right = ax.secondary_yaxis("right")
        right.set_yticks(range(len(rows)), [VERDICT_PL[r["verdict"]] for _, r in rows])
        right.tick_params(length=0)
        right.spines["right"].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3)
        save_figure(fig, stem, dict(cfg))
    return True


# writing and checking

def write_public(run_dir: Path, m: dict[str, Any], cfg: Mapping[str, Any]) -> None:
    """metrics.json, report.md, tables.docx, threshold_sweep.csv and the figures."""
    from src.eval.series_analysis import to_json

    a = cfg["series_analysis"]
    (run_dir / "metrics.json").write_text(to_json(m), encoding="utf-8")
    tables = build_tables(m)
    p = m["people"]
    intro = [(f"Osoby w serii: {p['n']}, w tym nowe: {p['n_new']}. Próg mówcy "
             f"{num(m['speaker_threshold'], 4)}, próg detektora {num(m['cm_threshold'], 4)}. "
             "Zasady: `docs/ANALYSIS_PLAN.md`.")]
    (run_dir / "report.md").write_text(render_md(f"Analiza serii {m['series']}", intro, tables),
                                       encoding="utf-8")
    render_docx(tables, run_dir / "tables.docx", a["docx"])
    sweep = m["threshold_sweep"]
    if not _hidden(sweep):
        with open(run_dir / "threshold_sweep.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(sweep["rows"][0]))
            w.writeheader()
            w.writerows(sweep["rows"])
        if not plot_sweep(m, run_dir / "threshold_sweep", a["figure"]):
            print("No threshold_sweep figure: it shows new speakers only, and there are no offline "
                  "FAR and FRR trials of new speakers.")
    else:
        print("No threshold_sweep figure: the group of new speakers is too small to publish.")
    if not plot_criteria(m, run_dir / "criteria", a["figure"]):
        print("No criteria figure: no criterion has a published result with an upper bound.")


PERSON_RE = re.compile(r"spk\d+", re.IGNORECASE)
ATTEMPT_RE = re.compile(r"(?:attempt|pr[oó]b\w*)\s*(?:id|nr|no\.?|#)\s*\d+|\.wav\b", re.IGNORECASE)
ID_KEYS = re.compile(r"^(?:id|ids|.*_ids?|attempt|clip|unit|speaker|claimed|asr_text)$")


# name of the run; kind of cluster in the bounds, with counts below it
NOT_IDS = ("run_id", "speaker")


def _keys(node: Any) -> Iterable[str]:
    if isinstance(node, Mapping):
        for k, v in node.items():
            yield str(k)
            yield from _keys(v)
    elif isinstance(node, list):
        for v in node:
            yield from _keys(v)


def _pdf_text(data: bytes) -> str:
    """Everything in a PDF except embedded fonts, with the compressed streams unpacked."""
    out, pos = [], 0
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", data, re.DOTALL):
        head = data[pos:m.start()]
        out.append(head)
        pos = m.end()
        info = head[head.rfind(b" obj"):]
        if b"/Length1" in info:                       # a font program
            continue
        # an object, not zlib.decompress: the line end before "endstream" follows the data
        out.append(zlib.decompressobj().decompress(m[1]) if b"/FlateDecode" in info else m[1])
    text = b"\n".join([*out, data[pos:]]).decode("latin-1").replace("\0", "")   # two-byte codes
    # "[ (sp) 1.2 (k02) ] TJ": letters of one word are split by their spacing
    return text + "\n" + re.sub(r"\)\s*-?[\d.]+\s*\(", "", text)


def file_text(p: Path) -> str:
    """Readable content of a public file; Word files, PDF streams and image metadata are unpacked.

    Compressed bytes are never searched: by chance they can spell anything, also a name.
    """
    if p.suffix == ".docx":
        with zipfile.ZipFile(p) as z:
            xml = "\n".join(z.read(n).decode("utf-8", "ignore") for n in z.namelist())
        return re.sub(r"<[^>]+>", " ", xml) + xml
    if p.suffix == ".pdf":
        return _pdf_text(p.read_bytes())
    if p.suffix == ".png":
        from PIL import Image

        with Image.open(p) as im:
            im.load()                                 # metadata can also follow the pixels
            return "\n".join(f"{k}: {v}" for k, v in im.info.items())
    return p.read_bytes().decode("utf-8", "ignore")


def privacy_errors(run_dir: Path, author: str) -> list[str]:
    """Problems in the public files of a run: people other than the author, attempt numbers.

    The names found are not repeated, only the file. Of a PNG only the metadata can be read; its
    words are those of the PDF drawn by the same call, which is checked.
    """
    bad = []
    for p in sorted(q for q in run_dir.iterdir() if q.is_file()):
        text = file_text(p)
        if {x.lower() for x in PERSON_RE.findall(text)} - {author}:
            bad.append(f"{p.name}: another person")
        if ATTEMPT_RE.search(text):
            bad.append(f"{p.name}: a single attempt or clip")
        if p.suffix == ".json" and any(
                ID_KEYS.match(k) and k not in NOT_IDS for k in _keys(json.loads(text))):
            bad.append(f"{p.name}: an identifier column")
    return bad
