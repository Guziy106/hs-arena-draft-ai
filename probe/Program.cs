using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading;
using HackF5.UnitySpy.HearthstoneLib;
using HackF5.UnitySpy.HearthstoneLib.Detail.ArenaInfo;
using HackF5.UnitySpy.HearthstoneLib.Detail.GameDbf;

namespace ArenaDraftProbe
{
    internal sealed class CardOptionDto
    {
        [JsonPropertyName("card_id")]
        public string CardId { get; set; } = "";

        [JsonPropertyName("package_card_ids")]
        public List<string> PackageCardIds { get; set; } = new List<string>();
    }

    internal sealed class ProbeSnapshot
    {
        [JsonPropertyName("status")]
        public string Status { get; set; } = "waiting_for_hearthstone";

        [JsonPropertyName("detail")]
        public string Detail { get; set; }

        [JsonPropertyName("pid")]
        public int? Pid { get; set; }

        [JsonPropertyName("scene_mode")]
        public string SceneMode { get; set; }

        [JsonPropertyName("game_type")]
        public string GameType { get; set; }

        [JsonPropertyName("draft_mode")]
        public string DraftMode { get; set; }

        [JsonPropertyName("draft_step")]
        public string DraftStep { get; set; }

        [JsonPropertyName("client_state")]
        public string ClientState { get; set; }

        [JsonPropertyName("session_state")]
        public string SessionState { get; set; }

        [JsonPropertyName("hero_card_id")]
        public string HeroCardId { get; set; }

        [JsonPropertyName("wins")]
        public int? Wins { get; set; }

        [JsonPropertyName("losses")]
        public int? Losses { get; set; }

        [JsonPropertyName("draft_slot")]
        public int? DraftSlot { get; set; }

        [JsonPropertyName("hero_options")]
        public List<string> HeroOptions { get; set; }

        [JsonPropertyName("card_options")]
        public List<CardOptionDto> CardOptions { get; set; }

        [JsonPropertyName("package_card_options")]
        public List<string> PackageCardOptions { get; set; }

        [JsonPropertyName("deck_size")]
        public int DeckSize { get; set; }

        [JsonPropertyName("deck_cards")]
        public List<string> DeckCards { get; set; }

        [JsonPropertyName("diagnostics")]
        public string Diagnostics { get; set; }
    }

    internal static class Program
    {
        private static readonly JsonSerializerOptions CompactJsonOptions = new JsonSerializerOptions
        {
            DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
            WriteIndented = false,
        };

        private static int Main(string[] args)
        {
            Console.OutputEncoding = new UTF8Encoding(false);

            int intervalMs = 300;
            bool once = false;
            bool pretty = false;
            bool includeDiagnostics = false;
            string processName = "Hearthstone";

            for (int i = 0; i < args.Length; i++)
            {
                switch (args[i])
                {
                    case "--interval-ms" when i + 1 < args.Length:
                        if (int.TryParse(args[++i], out int parsed) && parsed >= 50)
                        {
                            intervalMs = parsed;
                        }
                        break;
                    case "--once":
                        once = true;
                        break;
                    case "--pretty":
                        pretty = true;
                        break;
                    case "--diag":
                        includeDiagnostics = true;
                        break;
                    case "--process" when i + 1 < args.Length:
                        processName = args[++i];
                        break;
                }
            }

            using var cts = new CancellationTokenSource();
            Console.CancelKeyPress += (_, e) =>
            {
                e.Cancel = true;
                cts.Cancel();
            };

            if (pretty)
            {
                Console.Error.WriteLine($"[ArenaDraftProbe] x64 严格只读探针已启动 (interval={intervalMs}ms, process={processName}, 按 Ctrl+C 退出)");
            }

            MindVision mindVision = null;
            int? attachedPid = null;
            string lastPayload = null;

            try
            {
                while (!cts.IsCancellationRequested)
                {
                    ProbeSnapshot snapshot = PollOnce(
                        processName,
                        includeDiagnostics,
                        ref mindVision,
                        ref attachedPid);

                    string json = JsonSerializer.Serialize(snapshot, CompactJsonOptions);
                    if (once || json != lastPayload)
                    {
                        lastPayload = json;
                        if (pretty)
                        {
                            PrintPretty(snapshot);
                        }
                        else
                        {
                            Console.WriteLine(json);
                            Console.Out.Flush();
                        }
                    }

                    if (once)
                    {
                        break;
                    }

                    try
                    {
                        TaskDelayWithCancel(intervalMs, cts.Token);
                    }
                    catch (OperationCanceledException)
                    {
                        break;
                    }
                }
            }
            finally
            {
                DisposeMindVision(ref mindVision, ref attachedPid);
            }

            return 0;
        }

        private static void TaskDelayWithCancel(int ms, CancellationToken token)
        {
            token.WaitHandle.WaitOne(ms);
        }

        private static void DisposeMindVision(ref MindVision mindVision, ref int? attachedPid)
        {
            if (mindVision != null)
            {
                try { mindVision.Dispose(); } catch { }
                mindVision = null;
            }
            attachedPid = null;
        }

        private static ProbeSnapshot PollOnce(
            string processName,
            bool includeDiagnostics,
            ref MindVision mindVision,
            ref int? attachedPid)
        {
            Process proc = null;
            try
            {
                var procs = Process.GetProcessesByName(processName);
                proc = procs.FirstOrDefault();
                for (int i = 1; i < procs.Length; i++)
                {
                    procs[i].Dispose();
                }
            }
            catch (Exception ex)
            {
                DisposeMindVision(ref mindVision, ref attachedPid);
                return new ProbeSnapshot { Status = "error", Detail = $"枚举进程失败: {ex.Message}" };
            }

            if (proc == null)
            {
                DisposeMindVision(ref mindVision, ref attachedPid);
                return new ProbeSnapshot { Status = "waiting_for_hearthstone" };
            }

            int pid = proc.Id;
            proc.Dispose();

            if (mindVision == null || attachedPid != pid)
            {
                DisposeMindVision(ref mindVision, ref attachedPid);
                try
                {
                    mindVision = new MindVision(handler: null, inputProcessName: processName, inputProcessId: pid);
                    attachedPid = pid;
                }
                catch (Exception ex)
                {
                    return new ProbeSnapshot
                    {
                        Status = "connecting",
                        Pid = pid,
                        Detail = ex.Message,
                    };
                }
            }

            try
            {
                var mv = mindVision;
                var scene = mv.GetSceneMode();
                var snap = new ProbeSnapshot
                {
                    Status = "ok",
                    Pid = pid,
                    SceneMode = scene?.ToString() ?? "UNKNOWN",
                };

                if (scene == SceneModeEnum.DRAFT)
                {
                    var gameType = SafeRead(() => mv.GetArenaGameMode());
                    var draftMode = SafeRead(() => mv.GetArenaDraftMode());
                    var draftStep = SafeRead(() => mv.GetArenaDraftStep());
                    var clientState = SafeRead(() => mv.GetArenaClientState());
                    var sessionState = SafeRead(() => mv.GetArenaSessionState());
                    var arenaInfo = SafeRead(() => mv.GetArenaInfo());
                    var heroOptions = SafeRead(() => mv.GetArenaHeroOptions());
                    var cardOptions = SafeRead(() => mv.GetArenaCardOptions());
                    var packageOptions = SafeRead(() => mv.GetArenaPackageCardOptions());

                    bool isUnderground = gameType == GameType.GT_UNDERGROUND_ARENA;
                    int? draftSlot = isUnderground
                        ? SafeRead(() => mv.GetArenaUndergroundCurrentDraftSlot())
                        : SafeRead(() => mv.GetArenaCurrentDraftSlot());

                    snap.GameType = gameType?.ToString();
                    snap.DraftMode = draftMode?.ToString();
                    snap.DraftStep = draftStep?.ToString();
                    snap.ClientState = clientState?.ToString();
                    snap.SessionState = sessionState?.ToString();
                    snap.HeroCardId = arenaInfo?.HeroCardId;
                    snap.Wins = arenaInfo?.Wins;
                    snap.Losses = arenaInfo?.Losses;
                    snap.DraftSlot = draftSlot;

                    if (heroOptions != null && heroOptions.Count > 0)
                    {
                        snap.HeroOptions = heroOptions;
                    }

                    if (cardOptions != null && cardOptions.Count > 0)
                    {
                        snap.CardOptions = cardOptions.Select(o => new CardOptionDto
                        {
                            CardId = o?.CardId ?? "",
                            PackageCardIds = o?.PackageCardIds ?? new List<string>(),
                        }).ToList();
                    }

                    if (packageOptions != null && packageOptions.Count > 0)
                    {
                        snap.PackageCardOptions = packageOptions;
                    }

                    var deckList = arenaInfo?.Deck?.DeckList;
                    if (deckList != null)
                    {
                        snap.DeckCards = deckList.ToList();
                        snap.DeckSize = snap.DeckCards.Count;
                    }

                    if (includeDiagnostics)
                    {
                        snap.Diagnostics = SafeRead(() => mv.GetArenaDraftDiagnostics());
                    }
                }

                return snap;
            }
            catch (Exception ex)
            {
                // 进程可能已退出或重启，下一轮重连
                DisposeMindVision(ref mindVision, ref attachedPid);
                return new ProbeSnapshot
                {
                    Status = "reconnecting",
                    Pid = pid,
                    Detail = ex.Message,
                };
            }
        }

        private static T SafeRead<T>(Func<T> getter)
        {
            try
            {
                return getter();
            }
            catch
            {
                return default;
            }
        }

        private static void PrintPretty(ProbeSnapshot s)
        {
            string ts = DateTime.Now.ToString("HH:mm:ss.fff");
            Console.WriteLine($"================ [{ts}] status={s.Status} pid={s.Pid} ================");
            if (s.Status != "ok")
            {
                if (!string.IsNullOrEmpty(s.Detail))
                {
                    Console.WriteLine($"  detail: {s.Detail}");
                }
                return;
            }

            Console.WriteLine($"  scene={s.SceneMode} | game_type={s.GameType} | mode={s.DraftMode} | step={s.DraftStep}");
            if (s.SceneMode != "DRAFT")
            {
                return;
            }

            Console.WriteLine($"  hero={s.HeroCardId ?? "(未选)"} | slot={s.DraftSlot} | record={s.Wins}-{s.Losses} | deck_size={s.DeckSize}");
            if (s.HeroOptions != null && s.HeroOptions.Count > 0)
            {
                Console.WriteLine($"  [选英雄候选] {string.Join(" | ", s.HeroOptions)}");
            }
            if (s.CardOptions != null && s.CardOptions.Count > 0)
            {
                Console.WriteLine("  [3选1候选牌]:");
                for (int i = 0; i < s.CardOptions.Count; i++)
                {
                    var opt = s.CardOptions[i];
                    string pkg = (opt.PackageCardIds != null && opt.PackageCardIds.Count > 0)
                        ? $"  + 传说包配牌: [{string.Join(", ", opt.PackageCardIds)}]"
                        : "";
                    Console.WriteLine($"    {i + 1}. {opt.CardId}{pkg}");
                }
            }
            if (s.DeckCards != null && s.DeckCards.Count > 0)
            {
                var grouped = s.DeckCards
                    .GroupBy(c => c)
                    .OrderBy(g => g.Key, StringComparer.Ordinal)
                    .Select(g => g.Count() > 1 ? $"{g.Key} x{g.Count()}" : g.Key);
                Console.WriteLine($"  [已选卡组 ({s.DeckSize}张)] {string.Join(", ", grouped)}");
            }
            if (!string.IsNullOrEmpty(s.Diagnostics))
            {
                Console.WriteLine($"  [diag] {s.Diagnostics}");
            }
        }
    }
}
