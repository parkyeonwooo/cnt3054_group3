# -*- coding: utf-8 -*-
"""
유튜브 재생목록 댓글 크롤러 (YouTube Data API v3)
=================================================

재생목록의 '첫 영상 링크'(또는 재생목록 링크)를 붙여넣으면,
그 재생목록에 들어있는 모든 영상을 순서대로 돌면서 댓글을 수집해
CSV 파일로 저장합니다.

- 언어/환경 : Python 3 (certifi 패키지 필요)
- GUI       : tkinter (파이썬 기본 포함)
- 데이터    : YouTube Data API v3 (무료 API 키 필요)

VS Code에서 이 파일을 열고 그대로 실행(F5 또는 ▷)하면 바로 창이 뜹니다.

※ API 키 발급 방법은 함께 드린 README 파일을 참고하세요.
"""

import os
import re
import csv
import json
import queue
import ssl
import threading
from datetime import datetime, timezone, timedelta
from urllib import request, parse
from urllib.error import HTTPError, URLError

import certifi
import tkinter as tk
from tkinter import ttk, filedialog, messagebox


# ---------------------------------------------------------------------------
# 상수
# ---------------------------------------------------------------------------
API_BASE = "https://www.googleapis.com/youtube/v3/"
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
KST = timezone(timedelta(hours=9))  # 한국 시간
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())

# CSV 컬럼 순서 (요청하신 필수 항목 + 유용한 추가 항목)
CSV_HEADERS = [
    "영상링크",       # 댓글이 달린 영상 주소
    "영상제목",       # 영상 제목
    "닉네임",         # 댓글 작성자 표시 이름
    "작성자ID",       # 댓글 작성자 채널 ID (유튜브 고유 아이디)
    "작성자채널URL",  # 작성자 채널 주소 (추가)
    "댓글내용",       # 댓글 본문
    "좋아요수",       # 좋아요 개수
    "작성날짜",       # 작성 일시 (한국시간)
    "댓글유형",       # '댓글' 또는 '답글' (추가)
    "답글수",         # 해당 댓글에 달린 답글 개수 (추가)
    "댓글ID",         # 댓글 고유 ID (추가)
]


# ---------------------------------------------------------------------------
# YouTube API 호출 유틸
# ---------------------------------------------------------------------------
class ApiError(Exception):
    """API 호출 관련 오류."""

    def __init__(self, message, reason=None):
        super().__init__(message)
        self.reason = reason


def api_request(endpoint, params):
    """YouTube Data API에 GET 요청을 보내고 JSON(dict)을 돌려준다."""
    url = API_BASE + endpoint + "?" + parse.urlencode(params)
    req = request.Request(url, headers={"User-Agent": "yt-comment-crawler/1.0"})
    try:
        with request.urlopen(req, timeout=30, context=SSL_CONTEXT) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except HTTPError as e:
        # API가 돌려준 오류 본문에서 원인을 최대한 뽑아낸다.
        detail, reason = "", None
        try:
            body = json.loads(e.read().decode("utf-8"))
            err = body.get("error", {})
            detail = err.get("message", "")
            errors = err.get("errors", [])
            if errors:
                reason = errors[0].get("reason")
        except Exception:
            pass
        if reason == "quotaExceeded":
            raise ApiError("API 일일 사용량(quota)을 모두 소진했습니다. 내일 다시 시도하거나 다른 API 키를 사용하세요.", reason)
        if reason in ("keyInvalid", "badRequest") or e.code == 400:
            raise ApiError("API 키가 올바르지 않거나 요청이 잘못되었습니다. 키를 다시 확인하세요.\n(%s)" % detail, reason)
        if reason in ("accessNotConfigured", "forbidden") or e.code == 403:
            raise ApiError("API 접근이 거부되었습니다. Google Cloud에서 'YouTube Data API v3'가 사용 설정되어 있는지 확인하세요.\n(%s)" % detail, reason)
        raise ApiError("API 오류 (HTTP %s): %s" % (e.code, detail or reason or ""), reason)
    except URLError as e:
        raise ApiError("네트워크 연결에 실패했습니다: %s" % e.reason)


# ---------------------------------------------------------------------------
# 링크 파싱
# ---------------------------------------------------------------------------
def extract_playlist_id(url):
    """영상/재생목록 링크에서 재생목록 ID(list=...)를 추출한다."""
    url = url.strip()
    # 1) list= 파라미터가 있으면 그대로 사용
    m = re.search(r"[?&]list=([A-Za-z0-9_\-]+)", url)
    if m:
        return m.group(1)
    # 2) 링크 전체가 재생목록 ID 형태(PL..., UU..., FL..., OL... 등)인 경우
    if re.fullmatch(r"[A-Za-z0-9_\-]{12,}", url) and url[:2] in ("PL", "UU", "FL", "OL", "RD", "LL"):
        return url
    return None


def to_kst(iso_time):
    """ISO8601(UTC) 문자열을 한국시간 문자열로 변환한다."""
    if not iso_time:
        return ""
    try:
        dt = datetime.strptime(iso_time, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        return dt.astimezone(KST).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return iso_time


# ---------------------------------------------------------------------------
# 재생목록 → 영상 목록
# ---------------------------------------------------------------------------
def fetch_playlist_videos(playlist_id, api_key):
    """재생목록 안의 모든 (video_id, 제목) 목록을 순서대로 반환한다."""
    videos = []
    page_token = None
    while True:
        params = {
            "part": "snippet,contentDetails,status",
            "playlistId": playlist_id,
            "maxResults": 50,
            "key": api_key,
        }
        if page_token:
            params["pageToken"] = page_token
        data = api_request("playlistItems", params)
        for item in data.get("items", []):
            content = item.get("contentDetails", {})
            snippet = item.get("snippet", {})
            video_id = content.get("videoId")
            title = snippet.get("title", "")
            if not video_id:
                continue
            # 비공개/삭제된 영상은 댓글을 가져올 수 없으므로 건너뛴다.
            if title in ("Private video", "Deleted video"):
                continue
            videos.append((video_id, title))
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    return videos


# ---------------------------------------------------------------------------
# 영상 → 댓글 목록
# ---------------------------------------------------------------------------
def _row_from_comment_snippet(snippet, video_url, video_title, comment_id,
                              is_reply, reply_count):
    """API 댓글 snippet을 CSV 한 줄(dict)로 변환한다."""
    author_channel = snippet.get("authorChannelId", {})
    return {
        "영상링크": video_url,
        "영상제목": video_title,
        "닉네임": snippet.get("authorDisplayName", ""),
        "작성자ID": author_channel.get("value", "") if isinstance(author_channel, dict) else "",
        "작성자채널URL": snippet.get("authorChannelUrl", ""),
        "댓글내용": snippet.get("textOriginal", snippet.get("textDisplay", "")),
        "좋아요수": snippet.get("likeCount", 0),
        "작성날짜": to_kst(snippet.get("publishedAt", "")),
        "댓글유형": "답글" if is_reply else "댓글",
        "답글수": reply_count,
        "댓글ID": comment_id,
    }


def fetch_replies(parent_id, api_key):
    """특정 댓글(parent_id)에 달린 모든 답글을 반환한다."""
    replies = []
    page_token = None
    while True:
        params = {
            "part": "snippet",
            "parentId": parent_id,
            "maxResults": 100,
            "textFormat": "plainText",
            "key": api_key,
        }
        if page_token:
            params["pageToken"] = page_token
        data = api_request("comments", params)
        for item in data.get("items", []):
            replies.append((item.get("id", ""), item.get("snippet", {})))
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    return replies


def iter_video_comments(video_id, video_title, api_key):
    """
    한 영상의 모든 댓글(대댓글 포함)을 한 줄씩(dict) 생성(yield)한다.
    댓글이 꺼져 있으면 ApiError(reason='commentsDisabled')를 던진다.
    """
    video_url = "https://www.youtube.com/watch?v=" + video_id
    page_token = None
    while True:
        params = {
            "part": "snippet,replies",
            "videoId": video_id,
            "maxResults": 100,
            "order": "time",
            "textFormat": "plainText",
            "key": api_key,
        }
        if page_token:
            params["pageToken"] = page_token

        try:
            data = api_request("commentThreads", params)
        except ApiError as e:
            if e.reason in ("commentsDisabled", "videoNotFound"):
                # 댓글이 비활성화된 영상 → 조용히 건너뛴다.
                raise
            raise

        for item in data.get("items", []):
            thread_snippet = item.get("snippet", {})
            reply_count = thread_snippet.get("totalReplyCount", 0)
            top = item.get("snippet", {}).get("topLevelComment", {})
            top_id = top.get("id", "")
            top_snippet = top.get("snippet", {})

            # 최상위 댓글
            yield _row_from_comment_snippet(
                top_snippet, video_url, video_title, top_id,
                is_reply=False, reply_count=reply_count,
            )

            # 답글(대댓글)
            if reply_count:
                loaded = item.get("replies", {}).get("comments", [])
                # commentThreads가 일부 답글만 주는 경우 전체를 다시 요청
                if len(loaded) >= reply_count:
                    reply_items = [(c.get("id", ""), c.get("snippet", {})) for c in loaded]
                else:
                    reply_items = fetch_replies(top_id, api_key)
                for rid, rsnippet in reply_items:
                    yield _row_from_comment_snippet(
                        rsnippet, video_url, video_title, rid,
                        is_reply=True, reply_count=0,
                    )

        page_token = data.get("nextPageToken")
        if not page_token:
            break


# ---------------------------------------------------------------------------
# GUI 애플리케이션
# ---------------------------------------------------------------------------
class CrawlerApp:
    PREVIEW_LIMIT = 500  # 미리보기 창에 표시할 최대 행 수 (CSV에는 전부 저장됨)

    def __init__(self, root):
        self.root = root
        self.root.title("유튜브 재생목록 댓글 크롤러")
        self.root.geometry("980x680")
        self.root.minsize(820, 560)

        self.msg_queue = queue.Queue()   # 작업 스레드 → GUI 통신용
        self.worker = None
        self.stop_flag = threading.Event()
        self.preview_count = 0

        self._build_ui()
        self._load_config()
        self.root.after(100, self._poll_queue)

    # -- UI 구성 -----------------------------------------------------------
    def _build_ui(self):
        pad = {"padx": 8, "pady": 4}
        top = ttk.Frame(self.root)
        top.pack(fill="x", **pad)

        # API 키 입력
        ttk.Label(top, text="YouTube API 키:").grid(row=0, column=0, sticky="w")
        self.api_var = tk.StringVar()
        self.api_entry = ttk.Entry(top, textvariable=self.api_var, show="•", width=55)
        self.api_entry.grid(row=0, column=1, sticky="we", padx=6)
        self.show_key_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="표시", variable=self.show_key_var,
                        command=self._toggle_key).grid(row=0, column=2, sticky="w")
        ttk.Button(top, text="키 저장", command=self._save_config).grid(row=0, column=3, padx=4)

        # 재생목록 첫 영상 링크
        ttk.Label(top, text="재생목록 첫 영상 링크:").grid(row=1, column=0, sticky="w")
        self.url_var = tk.StringVar()
        self.url_entry = ttk.Entry(top, textvariable=self.url_var, width=55)
        self.url_entry.grid(row=1, column=1, sticky="we", padx=6)
        ttk.Label(top, text="(재생목록(list=)이 포함된 링크)",
                  foreground="#888").grid(row=1, column=2, columnspan=2, sticky="w")

        top.columnconfigure(1, weight=1)

        # 버튼 줄
        btns = ttk.Frame(self.root)
        btns.pack(fill="x", **pad)
        self.start_btn = ttk.Button(btns, text="댓글 추출하기", command=self._on_start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(btns, text="중지", command=self._on_stop, state="disabled")
        self.stop_btn.pack(side="left", padx=6)
        self.save_btn = ttk.Button(btns, text="CSV 다시 저장", command=self._save_as, state="disabled")
        self.save_btn.pack(side="left")

        # 진행 상황
        prog = ttk.Frame(self.root)
        prog.pack(fill="x", **pad)
        self.status_var = tk.StringVar(value="대기 중입니다. API 키와 재생목록 링크를 입력하세요.")
        ttk.Label(prog, textvariable=self.status_var, font=("", 11, "bold")).pack(side="left")
        self.progress = ttk.Progressbar(prog, mode="determinate", length=220)
        self.progress.pack(side="right")

        # 미리보기 표
        preview_frame = ttk.LabelFrame(self.root, text="댓글 미리보기 (최대 %d개 표시 · 저장 파일에는 전부 포함)" % self.PREVIEW_LIMIT)
        preview_frame.pack(fill="both", expand=True, **pad)

        cols = ("영상제목", "닉네임", "댓글내용", "좋아요수", "작성날짜", "댓글유형")
        self.tree = ttk.Treeview(preview_frame, columns=cols, show="headings")
        widths = {"영상제목": 200, "닉네임": 110, "댓글내용": 360,
                  "좋아요수": 70, "작성날짜": 140, "댓글유형": 60}
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=widths[c], anchor="w")
        vsb = ttk.Scrollbar(preview_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        # 하단 로그
        self.log_var = tk.StringVar(value="")
        ttk.Label(self.root, textvariable=self.log_var, foreground="#555").pack(fill="x", padx=8, pady=(0, 6))

    def _toggle_key(self):
        self.api_entry.config(show="" if self.show_key_var.get() else "•")

    # -- 설정 저장/불러오기 -----------------------------------------------
    def _load_config(self):
        try:
            if os.path.exists(CONFIG_PATH):
                with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                self.api_var.set(cfg.get("api_key", ""))
        except Exception:
            pass

    def _save_config(self):
        try:
            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump({"api_key": self.api_var.get().strip()}, f)
            self.log_var.set("API 키를 저장했습니다. 다음 실행부터 자동으로 채워집니다.")
        except Exception as e:
            messagebox.showwarning("저장 실패", "API 키 저장에 실패했습니다: %s" % e)

    # -- 시작/중지 ---------------------------------------------------------
    def _on_start(self):
        api_key = self.api_var.get().strip()
        url = self.url_var.get().strip()
        if not api_key:
            messagebox.showwarning("입력 필요", "YouTube API 키를 입력하세요.")
            return
        playlist_id = extract_playlist_id(url)
        if not playlist_id:
            messagebox.showwarning(
                "링크 확인",
                "재생목록 ID를 찾지 못했습니다.\n\n"
                "재생목록에 있는 영상을 재생한 뒤 주소창의 링크를 복사하면\n"
                "'&list=...' 부분이 포함됩니다. 그 링크를 붙여넣어 주세요.")
            return

        # 저장 위치 미리 선택
        default_name = "youtube_comments_%s.csv" % datetime.now(KST).strftime("%Y%m%d_%H%M%S")
        save_path = filedialog.asksaveasfilename(
            title="CSV 저장 위치 선택",
            defaultextension=".csv",
            initialfile=default_name,
            filetypes=[("CSV 파일", "*.csv")],
        )
        if not save_path:
            return

        self.csv_path = save_path
        self.collected_rows = []
        self.preview_count = 0
        self.tree.delete(*self.tree.get_children())
        self.stop_flag.clear()

        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.save_btn.config(state="disabled")
        self.progress.config(value=0, maximum=100)
        self.status_var.set("재생목록 정보를 불러오는 중...")
        self.log_var.set("")

        self.worker = threading.Thread(
            target=self._run_crawl, args=(playlist_id, api_key, save_path), daemon=True)
        self.worker.start()

    def _on_stop(self):
        self.stop_flag.set()
        self.status_var.set("중지 요청됨... 현재 영상까지 저장 후 멈춥니다.")

    # -- 실제 크롤링(작업 스레드) -----------------------------------------
    def _run_crawl(self, playlist_id, api_key, save_path):
        try:
            self.msg_queue.put(("status", "재생목록 영상 목록을 가져오는 중..."))
            videos = fetch_playlist_videos(playlist_id, api_key)
            total = len(videos)
            if total == 0:
                self.msg_queue.put(("error", "재생목록에서 영상을 찾지 못했습니다. 링크와 공개 여부를 확인하세요."))
                self.msg_queue.put(("done", None))
                return

            self.msg_queue.put(("max", total))

            # CSV 파일을 먼저 열고 한 줄씩 기록 (중간에 멈춰도 저장 유지)
            csv_file = open(save_path, "w", newline="", encoding="utf-8-sig")
            writer = csv.DictWriter(csv_file, fieldnames=CSV_HEADERS)
            writer.writeheader()

            total_comments = 0
            skipped = 0
            try:
                for idx, (video_id, title) in enumerate(videos, start=1):
                    if self.stop_flag.is_set():
                        break
                    self.msg_queue.put(("progress", (idx, total, title)))
                    try:
                        count_this = 0
                        for row in iter_video_comments(video_id, title, api_key):
                            writer.writerow(row)
                            total_comments += 1
                            count_this += 1
                            self.msg_queue.put(("row", row))
                            if self.stop_flag.is_set():
                                break
                        csv_file.flush()
                    except ApiError as e:
                        if e.reason in ("commentsDisabled", "videoNotFound"):
                            skipped += 1
                            self.msg_queue.put(("log", "댓글 사용 안 함/접근 불가로 건너뜀: %s" % title))
                            continue
                        # quota 초과 등 치명적 오류는 중단
                        self.msg_queue.put(("error", str(e)))
                        break
            finally:
                csv_file.close()

            summary = "완료: 영상 %d개 처리, 댓글 %d개 저장" % (
                min(len(videos), total), total_comments)
            if skipped:
                summary += " (댓글 꺼진 영상 %d개 건너뜀)" % skipped
            self.msg_queue.put(("finished", (summary, save_path, total_comments)))
        except ApiError as e:
            self.msg_queue.put(("error", str(e)))
        except Exception as e:
            self.msg_queue.put(("error", "예기치 못한 오류: %s" % e))
        finally:
            self.msg_queue.put(("done", None))

    # -- 큐 폴링(메인 스레드에서 GUI 갱신) --------------------------------
    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.msg_queue.get_nowait()
                if kind == "status":
                    self.status_var.set(payload)
                elif kind == "max":
                    self.progress.config(maximum=payload, value=0)
                elif kind == "progress":
                    idx, total, title = payload
                    self.progress.config(value=idx)
                    self.status_var.set("총 %d개 영상 중 %d번째 영상 분석 중" % (total, idx))
                    self.log_var.set("현재 영상: %s" % title)
                elif kind == "row":
                    self._add_preview_row(payload)
                elif kind == "log":
                    self.log_var.set(payload)
                elif kind == "error":
                    messagebox.showerror("오류", payload)
                elif kind == "finished":
                    summary, path, count = payload
                    self.status_var.set(summary)
                    self.log_var.set("저장 위치: %s" % path)
                    self.last_saved_path = path
                    if count > 0:
                        self.save_btn.config(state="normal")
                    messagebox.showinfo("완료", "%s\n\n저장 위치:\n%s" % (summary, path))
                elif kind == "done":
                    self.start_btn.config(state="normal")
                    self.stop_btn.config(state="disabled")
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _add_preview_row(self, row):
        if self.preview_count >= self.PREVIEW_LIMIT:
            return
        content = row["댓글내용"].replace("\n", " ")
        if len(content) > 120:
            content = content[:120] + "…"
        self.tree.insert("", "end", values=(
            row["영상제목"], row["닉네임"], content,
            row["좋아요수"], row["작성날짜"], row["댓글유형"],
        ))
        self.preview_count += 1
        # 항상 최신 행이 보이도록 스크롤
        children = self.tree.get_children()
        if children:
            self.tree.see(children[-1])

    def _save_as(self):
        """이미 저장된 CSV를 다른 위치로 복사 저장."""
        src = getattr(self, "last_saved_path", None)
        if not src or not os.path.exists(src):
            messagebox.showinfo("안내", "먼저 댓글 추출을 완료하세요.")
            return
        dst = filedialog.asksaveasfilename(
            title="CSV 다른 이름으로 저장", defaultextension=".csv",
            initialfile=os.path.basename(src), filetypes=[("CSV 파일", "*.csv")])
        if not dst:
            return
        try:
            with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
                fdst.write(fsrc.read())
            messagebox.showinfo("저장 완료", "저장했습니다:\n%s" % dst)
        except Exception as e:
            messagebox.showerror("저장 실패", str(e))


def main():
    root = tk.Tk()
    # 기본 테마 살짝 다듬기
    try:
        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")
    except Exception:
        pass
    CrawlerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
