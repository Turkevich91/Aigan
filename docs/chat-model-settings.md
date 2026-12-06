# Chat answer model controls

An admitted participant can select the primary answer model and reasoning for
the current chat and its topics. The primary answer can use a paid cloud model
or a configured local text model.

[Design](https://github.com/Turkevich91/Aigan/issues/216) ·
[Initial model panel](https://github.com/Turkevich91/Aigan/issues/217) ·
[Tool controls and local answers](https://github.com/Turkevich91/Aigan/issues/219).

## Commands and panel

- `/settings` opens the compact settings for the current chat. Its first row shows the reply length.
- `/model` opens the model panel directly.
- `/select_model astra-low 15m` selects Astra with low reasoning for 15 minutes.
- `/select_model spark 15m` selects local text generation (legacy alias `qwen`).
- `/select_model sol-medium persistent` keeps Sol/medium in this chat until another selection.
- `/select_model reset` or `default` restores the owner's persistent profile, or the deployment default if there is no owner profile. A member reset uses Sol/medium if that deployment default exceeds their permission or falls outside the catalog. When the owner resets, the chat returns to the deployment default.
- The panel provides model, supported reasoning, duration, Apply and Reset.
- Administrators can open **Інструменти** to change tool permissions for this chat.
- A selection without an explicit duration lasts 15 minutes. An explicit
  persistent selection lasts until reset.

The model panel shows the current effective model profile separately from its draft.
Changing a draft does not affect answers until Apply succeeds. A replaced,
expired, restarted or stale panel cannot overwrite a newer saved selection;
open a fresh panel to continue. Commands are deleted on a best-effort basis
after handling; this does not guarantee they were never visible. The panel
does not quote the command. **Закрити** deletes the panel message. Ephemeral
commands and the wider native command catalog are separate work.

Opening the model picker or selecting a model refreshes the provider's `/v1/models`
listing when its five-minute cache expires. Buttons show the exact model ID.
The panel shows the newest stable version in each supported family, followed by
the discovered local models when configured. Family aliases such as `sol` select the newest listed
version. Older listed versions are selectable by their full IDs. An exact command such as
`/select_model gpt-6.2-sol medium persistent` pins that release across catalog
refreshes and bot restarts. Existing persistent choices keep their exact IDs.

| Alias | Provider family or local service | Supported reasoning |
| --- | --- | --- |
| `astra` | Astra | low, medium, high, xhigh, max |
| `sol` | Sol | low, medium, high, xhigh, max |
| `terra` | Terra | none, low, medium, high, xhigh, max |
| `luna` | Luna | none, low, medium, high, xhigh, max |
| `spark` (legacy alias `qwen`) | Models served by the local Spark provider | Provider default |

Set `SPARK_BASE_URL` to the local Chat Completions endpoint and supply
`SPARK_API_KEY` if required. Aigan discovers model IDs through the provider's
models endpoint and refreshes the catalog after one minute or a missing-model
response. The menu shows the served IDs. Choose a specific model when several
are available. A sole replacement is followed automatically. When an existing
selection cannot be resolved, choose a model again in `/model`.

Direct photo questions use the selected local model after a successful native
image check. Photo memory and clip analysis have separate media selections.
Embeddings and other auxiliary roles use their configured providers.

Supported combinations are checked before persistence or inference. The catalog
describes API compatibility; it does not guarantee that an account has model
access, credit or quota. Provider errors must not silently select another model.
The unchanged configured default can still be used when it is outside this
catalog; resetting does not rewrite it.

If listing fails, the panel reuses its last successful in-memory catalog. On
a cold start it has the bundled catalog until discovery succeeds. A model
removed from a successful listing is unavailable for new selections. A saved
profile that the provider has retired can be replaced through the panel.
The list API supplies model identities. The family rules above determine the
available controls. Runtime cost estimates use exact known rates.

Capability and discovery sources:
[List models](https://developers.openai.com/api/reference/resources/models/methods/list),
[Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra),
[Astra](https://developers.openai.com/api/docs/models/gpt-6.2-astra),
[Sol](https://developers.openai.com/api/docs/models/gpt-6.2-sol),
[Luna](https://developers.openai.com/api/docs/models/gpt-6-luna).

## Reply length

An Aigan administrator opens `/settings`, chooses **Довжина відповіді**, and taps
**Стисло**, **Звичайно** or **Докладно**. The choice is saved for this chat
and its topics. The hub reopens immediately. Other admitted participants can
see the current value. The single-setting reset restores inherited behavior.
The undo button names the previous setting and restores it if the saved revision is still current.

The next ordinary answer uses this preference, including when generated by the
local model. An explicit format or length requested for one answer takes priority.
Reply length controls how much explanation the bot normally gives. Token limits,
Telegram message splitting and archive retention are configured separately.
Existing chats inherit their usual behavior until an administrator chooses a value.

## Tool permissions

Open **Моделі медіаінструментів** from `/model` or `/settings` to select a model for YouTube audio transcription, saved photo descriptions, Telegram clips, TikTok or other public video links. A tap saves that tool’s choice for the current chat. **Типова модель інструмента** restores its deployment default. The primary answer profile, its timer and other media selections have separate settings.

New chats and tools reset to their defaults use `gpt-6-luna` for photo descriptions and `gpt-6.1-terra` for Telegram clips, TikTok and other public video links. These vision defaults use `none` reasoning effort. The TikTok model choice is saved even when the server has disabled link inspection or TikTok refuses the media download. In the latter case, participants can send the clip as a Telegram video attachment.

**Відео за посиланням** applies to an explicit question about a public HTTPS MP4 or an HTML page that declares its MP4 in a video player. An installation with frame extraction enabled can opt in with `PUBLIC_VIDEO_URL_ENABLED=true`. The default is off. Ask in the same message as the link or reply to the message containing it. Both web reading and public video analysis must be enabled for the chat. Eligible chats can select the locally qualified **Spark · model ID** model here as well.

YouTube uses public captions first. The audio menu offers file transcription models. The photo and video menus offer image-capable cloud models, including Mini. The video model interprets sampled frames and any extracted speech. Participants can make persistent vision selections within their chat model ceiling. Administrators and the owner can select from all supported options returned by discovery.

**Spark · model ID** appears under **Фото для пам’яті**, **Відео Telegram** and **Відео TikTok** after a background check reads a random number from a synthetic image. Use **Оновити** if the check was still running when the panel opened. Selecting the local model for photos sends one bounded still image with a fixed description request. For an available clip it answers the current question from up to four numbered samples in one image. Speech recognition, when requested, uses the configured cloud transcription route. The choices apply independently to future work in the current chat. **Типова модель інструмента** resets one choice.

Open **Інструменти** to allow or block web search and page reading, YouTube
transcripts, sending public internet images, random draws, video inspection or Sensity media checks independently.
Tapping a tool saves its new permission immediately. A check means the chat
permits it; deployment configuration and the selected model can still restrict
it. The YouTube control reads transcripts, not video frames.

Permissions cover all topics in the current chat and survive restarts, model
changes, model resets and expiry. **Відновити дозволи інструментів** resets
only the tool permissions. If another admin changed them, refresh before
editing. Disabling a tool blocks its next invocation; a side effect already in
progress cannot be recalled.

## State and request behavior

SQLite tracks the owner's persistent profile, the chat's persistent selection,
and any timed selection. An absolute UTC expiry and a revision survive restarts.
The first request or panel read at or after expiry uses the chat's persistent
selection, falling back to the deployment default when none is set. For example,
if the owner sets Luna/low and a participant selects Sol/medium persistently,
a temporary Astra/low selection returns to Sol/medium.

On upgrade, existing persistent choices and live deadlines are preserved.
Legacy settings lack an author. When the explicit owner is the sole configured
administrator, existing persistent profiles also establish the owner's limit.
With multiple administrators the owner can establish a higher limit by saving
the profile again.

Each admitted primary answer takes an immutable model/reasoning snapshot before
awaited generation work. A new selection or expiry affects subsequent requests,
including a request waiting for the chat's generation lock. It does not change
the middle of a running tool loop. Nested recovery retains the same snapshot.
Provider model, request settings and intended telemetry agree on that selection.

If settings cannot be read, primary answer generation stops before paid routing
or inference. An explicit request receives a short unavailable notice; background
prose is skipped. A storage failure never silently switches a saved inexpensive
selection to the configured default. Diagnostic self-check keeps its separate
operational behavior.

The override includes primary image answers for supported models. Without an
override, the existing interactive image profile remains intact. Background
vision, routing/classification, embeddings, transcription and other auxiliary
work keep their own configured model roles. No re-embedding is required.
Manual selection does not activate automatic model routing.
Requests with a manual override skip the shadow tier experiment; response-stage
telemetry still records the selected model and observed usage.

## Ownership and authorization contract

Each chat has independent model and tool settings. `chat_model_settings.py` owns the supported catalog,
validation, expiry and SQLite revision checks. `chat_model_ui.py` owns the thin
Telegram command/panel adapter. `main.py` owns admission, request snapshots and
propagation through existing model/settings/RunConfig seams. The implementation
uses a separate client for local text answers and reuses the existing memory
database location and admin/chat checks. Prompts and reminder timers do not own settings state.

The main administrator is the Telegram user explicitly configured in
`AIGAN_OWNER_USER_ID`. This user must also belong to `ADMIN_USER_IDS`.
When no owner is configured, the member persistent limit is Sol/medium.

| Actor in an admitted chat | Model controls | Tool settings |
| --- | --- | --- |
| Main administrator | A persistent choice also sets the chat's owner limit. A temporary choice only changes the active profile. | Can change and reset |
| Other Aigan administrator | Can select any available profile. Their selections do not set the owner limit. | Can change and reset |
| Ordinary participant, including a Telegram group admin without Aigan privileges | Can persist any profile through the higher of Sol/medium and the owner limit, inclusive. Above that limit, up to Astra/low for at most 15 minutes. | Cannot change or reset |
| Unadmitted, missing or anonymous actor, bot, or actor using a copied panel | No selection | No changes |

The catalog compares model family first and reasoning within the family.
With Spark set by the owner, a member can persist Sol/medium. With Astra/high
set by the owner, a member can lower to Astra/medium and later return to
Astra/high persistently. A member's downgrade preserves that right.

Only the participant who opened a panel can operate it. Each callback is bound
to its actor, chat, message, revision and expiry. A member's group commands that
change settings and their panel buttons verify current membership with Telegram.
The store compares revisions and checks
the member's authority within the write transaction.

```mermaid
sequenceDiagram
    participant T as Telegram command or callback
    participant U as Settings UI
    participant S as Chat settings store
    participant R as Primary answer runtime
    T->>U: Current actor, chat and validated action
    U->>U: Check actor role, chat, panel binding and revision
    alt Allowed and current
        U->>S: Apply or reset with expected revision
        S-->>U: Persisted selection
        U-->>T: Confirm effective settings
        R->>S: Resolve at admitted request start
        S-->>R: Immutable effective profile
    else Denied or stale
        U-->>T: No settings disclosure or mutation
    end
```

Settings controls, captions containing controls, panel replies and confirmation
text must not enter conversation history, embeddings, model input, media caching
or pending-turn assembly. Ordinary group admission and silence stay unchanged.
Provider availability is not required to open/reset settings.

## Verification and limits

Domain tests cover independent chats, persistent expiry, current-default reset,
revision races, malformed selections and supported reasoning. UI tests cover
admin and denied actors, stale/replayed/cross-chat callbacks, draft application
and truthful persistence failure. Runtime regressions cover concurrent requests,
mid-run changes, model/settings/telemetry agreement, unchanged auxiliary roles,
and controls bypassing conversation ingestion.

Native video analysis, billing lookup, ephemeral commands and automatic
provider failover are outside this release. Real Telegram client
appearance and account-specific model access require separate field acceptance;
mocked delivery and offline provider tests do not establish those outcomes.
