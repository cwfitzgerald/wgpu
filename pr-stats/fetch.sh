#!/bin/sh
# Fetch all gfx-rs/wgpu PRs updated since the cutoff, newest first, as JSON lines.
CUTOFF=2023-12-01T00:00:00Z
cursor=""
: > prs.jsonl
while :; do
  out=$(gh api graphql -f query='
    query($cursor: String) {
      repository(owner: "gfx-rs", name: "wgpu") {
        pullRequests(first: 100, after: $cursor, orderBy: {field: UPDATED_AT, direction: DESC}) {
          pageInfo { hasNextPage endCursor }
          nodes { number createdAt mergedAt closedAt updatedAt isDraft state author { login } }
        }
      }
    }' ${cursor:+-f cursor="$cursor"}) || exit 1
  echo "$out" | jq -c '.data.repository.pullRequests.nodes[]' >> prs.jsonl
  last=$(echo "$out" | jq -r '.data.repository.pullRequests.nodes[-1].updatedAt')
  more=$(echo "$out" | jq -r '.data.repository.pullRequests.pageInfo.hasNextPage')
  cursor=$(echo "$out" | jq -r '.data.repository.pullRequests.pageInfo.endCursor')
  [ "$more" = true ] || break
  [ "$last" \< "$CUTOFF" ] && break
done
wc -l prs.jsonl

# All open PRs. The loop above misses an open PR that has no update since the cutoff.
gh api graphql --paginate -f query='
query($endCursor: String) {
  repository(owner: "gfx-rs", name: "wgpu") {
    pullRequests(first: 100, after: $endCursor, states: OPEN) {
      pageInfo { hasNextPage endCursor }
      nodes { number createdAt mergedAt closedAt updatedAt isDraft state author { login } }
    }
  }
}' | jq -c '.data.repository.pullRequests.nodes[]' > open.jsonl

# Collaborators with their permission, and the avatars of the people with write permission.
gh api graphql --paginate -f query='
query($endCursor: String) {
  repository(owner: "gfx-rs", name: "wgpu") {
    collaborators(first: 100, after: $endCursor) {
      pageInfo { hasNextPage endCursor }
      edges { permission node { login avatarUrl(size: 64) } }
    }
  }
}' | jq -c '.data.repository.collaborators.edges[] | {login: .node.login, permission, avatar: .node.avatarUrl}' > collaborators.jsonl
mkdir -p avatars
jq -r 'select(.permission != "READ" and .permission != "TRIAGE") | [.login, .avatar] | @tsv' collaborators.jsonl |
  while IFS="$(printf '\t')" read -r login url; do curl -sL -o "avatars/$login.img" "$url"; done

# Dominant hue of each avatar, for the reviewer colors.
uv run avatar_colors.py avatars
