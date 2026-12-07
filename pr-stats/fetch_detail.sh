#!/bin/sh
# Fetch review detail for all gfx-rs/wgpu PRs created since the cutoff, as JSON lines.
CUTOFF=2023-12-11T00:00:00Z
cursor=""
: > detail.jsonl
while :; do
  tries=0
  until out=$(gh api graphql -f query='
    query($cursor: String) {
      repository(owner: "gfx-rs", name: "wgpu") {
        pullRequests(first: 25, after: $cursor, orderBy: {field: CREATED_AT, direction: DESC}) {
          pageInfo { hasNextPage endCursor }
          nodes {
            number createdAt mergedAt closedAt isDraft state authorAssociation
            additions deletions changedFiles reviewDecision
            author { login __typename }
            mergedBy { login }
            reviews(first: 40) { totalCount nodes { author { login } submittedAt state } }
            ready: timelineItems(itemTypes: [READY_FOR_REVIEW_EVENT], last: 1) { nodes { ... on ReadyForReviewEvent { createdAt } } }
            comments { totalCount }
          }
        }
      }
    }' ${cursor:+-f cursor="$cursor"} 2>/dev/null); do
    tries=$((tries + 1)); [ $tries -gt 5 ] && exit 1; sleep $((tries * 3))
  done
  echo "$out" | jq -c '.data.repository.pullRequests.nodes[]' >> detail.jsonl
  last=$(echo "$out" | jq -r '.data.repository.pullRequests.nodes[-1].createdAt')
  cursor=$(echo "$out" | jq -r '.data.repository.pullRequests.pageInfo.endCursor')
  [ "$last" \< "$CUTOFF" ] && break
done
wc -l detail.jsonl
