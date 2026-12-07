#!/usr/bin/env bash
# Sync this demo folder with its private GitHub repository.
#
# The script stages every change, commits it, rebases onto the upstream branch
# when the remote has new commits, then pushes to origin over SSH.
#
# Usage:
#   ./push_github.sh                       # timestamped commit message
#   ./push_github.sh -m "feat: 说明"        # custom commit message
#   ./push_github.sh -n                    # dry run, only list pending files
#
# Requirements: git 2.6+ (for `git rebase --autostash`) and a working SSH key
# for git@github.com:a749014/imu-gesture.git.

set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRY_RUN=0
MESSAGE=""

# usage: Print the supported command-line options to stdout.
# Parameters: none.
# Returns: exit code 0 after printing the help block.
# Example: usage
usage() {
  cat <<'EOF'
用法: ./push_github.sh [-m "提交说明"] [-n]

  -m, --message TEXT   自定义提交说明（默认 "更新仓库 YYYY-MM-DD HH:MM"）
  -n, --dry-run        只列出将要提交的文件，不提交、不推送
  -h, --help           显示本帮助

示例:
  ./push_github.sh
  ./push_github.sh -m "feat: 调整实时门控阈值"
  ./push_github.sh -n
EOF
}

# die: Print an error line to stderr and terminate the whole script.
# Parameters:
#   $1 - human readable error text (no trailing newline needed).
# Returns: never returns; the process exits with status 1.
# Example: die "当前目录不是 git 仓库"
die() {
  printf '错误: %s\n' "$1" >&2
  exit 1
}

# upstream: Resolve the tracking ref of the checked-out branch.
# Parameters: none.
# Returns: writes the ref name to stdout, e.g. "origin/main"; falls back to
#   "origin/<branch>" when no upstream is configured, and fails on detached HEAD.
# Example: ref="$(upstream)"
upstream() {
  local branch
  branch="$(git rev-parse --abbrev-ref HEAD)"
  [ "${branch}" != "HEAD" ] || die "当前处于 detached HEAD，无法确定推送目标"
  git rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null \
    || printf 'origin/%s\n' "${branch}"
}

# parse_args: Parse CLI options into the MESSAGE and DRY_RUN globals.
# Parameters:
#   $@ - raw script arguments; supports -m/--message, -n/--dry-run, -h/--help.
# Returns: exit code 0 on success; calls usage/exit for -h and die for bad input.
# Example: parse_args -m "docs: update README" -n
parse_args() {
  while [ $# -gt 0 ]; do
    case "$1" in
      -m|--message)
        [ $# -ge 2 ] || die "$1 需要一个提交说明参数"
        MESSAGE="$2"
        shift 2
        ;;
      -n|--dry-run)
        DRY_RUN=1
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        die "未知参数: $1（用 -h 查看用法）"
        ;;
    esac
  done
}

# main: Run the full fetch -> commit -> rebase -> push pipeline.
# Parameters:
#   $@ - CLI arguments forwarded to parse_args.
# Returns: exit code 0 when the repository is up to date or the push succeeds;
#   non-zero from git when a step fails (a rebase conflict leaves the tree in
#   rebase state and prints manual recovery hints).
# Example: main "$@"
main() {
  parse_args "$@"
  cd -- "${ROOT_DIR}"

  git rev-parse --is-inside-work-tree >/dev/null 2>&1 || die "当前目录不是 git 仓库"
  command -v git >/dev/null 2>&1 || die "找不到 git 命令"

  local ref branch pending
  ref="$(upstream)"
  branch="$(git rev-parse --abbrev-ref HEAD)"

  echo "==> 仓库: ${ROOT_DIR}"
  echo "==> 分支: ${branch}  (跟踪 ${ref})"

  git fetch --prune origin

  if git rev-parse --verify --quiet "${ref}" >/dev/null; then
    local behind
    behind="$(git rev-list --count "HEAD..${ref}")"
    if [ "${behind}" -gt 0 ]; then
      echo "==> 远程领先 ${behind} 个提交，先 rebase 到 ${ref}"
      # --autostash keeps local edits safe while replaying the commits.
      git rebase --autostash "${ref}" || {
        printf '错误: rebase 冲突。解决后执行:\n  git rebase --continue\n  git push origin %s\n' "${branch}" >&2
        exit 1
      }
    fi
  fi

  pending="$(git status --porcelain | wc -l | tr -d ' ')"
  if [ "${pending}" -eq 0 ]; then
    echo "==> 工作区没有变更"
  else
    echo "==> 待提交文件 (${pending}):"
    git status --short
    if [ "${DRY_RUN}" -eq 1 ]; then
      echo "==> dry-run：未提交、未推送"
      exit 0
    fi

    [ -n "${MESSAGE}" ] || MESSAGE="更新仓库 $(date '+%Y-%m-%d %H:%M')"

    git add -A
    # Skip the commit when every change was ignored by .gitignore.
    if git diff --cached --quiet; then
      echo "==> 暂存区为空（改动均被 .gitignore 忽略）"
    else
      git commit -m "${MESSAGE}"
    fi
  fi

  local ahead
  ahead="$(git rev-list --count "${ref}..HEAD")"
  if [ "${ahead}" -eq 0 ]; then
    echo "==> 已与 ${ref} 同步，无需推送"
    exit 0
  fi

  echo "==> 推送 ${ahead} 个提交到 ${ref}"
  if ! git push origin "HEAD:${branch}"; then
    echo "==> 推送被拒绝，远程可能又有新提交，重试一次" >&2
    git fetch origin
    git rebase --autostash "${ref}" || {
      printf '错误: rebase 冲突。解决后执行:\n  git rebase --continue\n  git push origin %s\n' "${branch}" >&2
      exit 1
    }
    git push origin "HEAD:${branch}"
  fi

  echo "==> 完成: $(git log -1 --pretty='%h %s')"
  echo "==> 远程: $(git remote get-url origin)"
}

main "$@"
