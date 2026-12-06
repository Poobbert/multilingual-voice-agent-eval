# Recording kit

How to collect the real-speech Japanese recordings. Speakers are remote and record on their own iPhone, by one of two routes:

1. **The recorder page** (first choice). You run `recorder.py` on your MacBook and open it to the internet through Tailscale Funnel. Each speaker gets a private link, reads one sentence at a time, and each clip is uploaded as it is made.
2. **A Voice Memo** (fallback). The speaker reads the numbered list into one recording and sends you the file. `asr-eval anchor import-memo` splits it into one clip per sentence.

Both routes end in the same place: `recordings/<speaker>/<speaker>_<id>.wav` and a `session_log.jsonl` that records the method, the device and the codec.

**Status:** the code is tested here, but not yet on an iPhone, and the Japanese texts are drafts. Do the try-out below, and have a native speaker check the texts, before recruiting anyone.

## What never happens

- No clip is rejected or dropped for how it sounds or for what a recognizer makes of it. The page only warns the speaker when a take is silent or distorted; redoing it is their choice.
- Nothing on this page or in the importer uses speech recognition.
- The audio never goes to a cloud speech or AI service. On route 1 it travels encrypted from the phone to your Mac; Tailscale's relays can't read it. On route 2 it passes through whatever app the speaker sends the file with.
- Nothing here goes into git: no audio, no tokens, no names.

## Before the first session

1. **Consent.** Send the text in `CONSENT.md` over LINE and wait for the reply, before any link or list goes out.
2. **Check the names Tailscale will publish.** Turning on HTTPS puts your Mac's machine name and your tailnet name into public certificate logs, and every speaker sees both in their link (`https://<machine>.<tailnet>.ts.net`). Look at both in the Tailscale admin console first. The machine name can be edited there; the tailnet name can be switched to a random one in the DNS settings. Do this before step 4 of "Start a session".
3. **Put the kit in a folder that isn't synced to iCloud.** Not Desktop or Documents if you sync those. `~/anchor-kit` is fine.
4. **Python.** `python3 --version` must print 3.9 or newer. macOS offers to install it the first time you run `python3`.

## The kit folder

On the PC:

```bash
uv run asr-eval anchor kit             # writes data/anchor/kit: 12 lists, S01 to S12
uv run asr-eval anchor kit --test      # writes data/anchor/kit-test: one short list for speaker S00
```

Each kit holds:

- `recorder.py`, `page.html` and `lists/`: what the recorder needs.
- `for_speakers/S03_list.txt`: the numbered list to send for a Voice Memo, Japanese only. `S03_list_more.txt` is the reserve, for a speaker who offers to read 50 more.
- `for_me/S03_review.tsv`: the same sentences with a machine-made romaji reading, for you.

Every list is 50 sentences plus 50 in reserve, drawn from the Japanese requests outside the dev subset and spread across functions. No two first lists share a sentence. Twelve lists are made so there are spares; a list nobody reads costs nothing.

## Try-out (do this first)

Copy `data/anchor/kit-test` to the Mac as `~/anchor-kit` (over Tailscale, `scp -r data/anchor/kit-test <mac>:~/anchor-kit`), start a session as below, open the S00 link on your iPhone, and go through the checklist at the end of this file. Delete `~/anchor-kit/recordings/S00` afterwards.

## Start a session

On the Mac, in the kit folder:

```bash
cd ~/anchor-kit
python3 recorder.py init               # once: makes a private token for every list
python3 recorder.py serve              # terminal 1: leave it running
```

In a second terminal:

```bash
tailscale funnel 8765                  # terminal 2: leave it running; it prints the public address
```

- The first time, Tailscale opens a page asking you to approve Funnel for your tailnet.
- If `tailscale` isn't found, the app's own copy is at `/Applications/Tailscale.app/Contents/MacOS/Tailscale`.
- Tailscale's documentation contradicts itself on which Mac version of the app supports Funnel. If the command refuses, its message names the reason: check it against Tailscale's Funnel documentation.

Then print the links, using the address Funnel printed:

```bash
python3 recorder.py links --base-url https://<machine>.<tailnet>.ts.net
python3 recorder.py links --base-url https://<machine>.<tailnet>.ts.net S03    # one speaker
```

A link is a secret: anyone who has it can record as that speaker. Send each one only to its speaker.

## During and after

```bash
python3 recorder.py status             # recorded / skipped / left, per speaker
python3 recorder.py revoke S03         # when S03 has finished: the link stops working
```

## Stop a session

1. Press Ctrl+C in the Funnel terminal.
2. Press Ctrl+C in the recorder terminal.
3. Confirm nothing is still public:

```bash
tailscale funnel status                # should list nothing
tailscale funnel reset                 # clears any Funnel setting that is left
```

Keep Funnel off whenever nobody is recording. While it is on, the recorder can be reached from the whole internet; it is built to do very little (see the top of `recorder.py`), but it should not be left open.

## Bring the recordings to the PC

```bash
scp -r <mac>:~/anchor-kit/recordings/S03 data/anchor/recordings/
```

`data/` is ignored by git.

## Route 2: a Voice Memo

1. Send the speaker their numbered list (`for_speakers/S03_list.txt` in the kit) and the Voice Memo message below.
2. When the file arrives, save it on the PC and run:

```bash
uv run asr-eval anchor import-memo S03 path/to/memo.m4a --skipped 7,23 --device "iPhone 14"
```

- `--reread 3,17` takes the numbers of sentences the speaker read twice after a slip: two clips are expected for each, the second is kept and the first set aside.
- `--skipped` takes the sentence numbers the speaker says they skipped. `--device` is whatever they tell you; leave it out if you don't know.
- When the number of clips matches the list and each clip is about as long as its sentence, the clips are saved in order.
- Otherwise nothing is saved. The command writes `data/anchor/review/S03/`: open `index.html` to play the clips that don't line up, fill in the last column of `fix.tsv` (a sentence number, or `-` for a clip that isn't a sentence), and run the same command again with `--apply`. The `proposed` column is only a guess from the clips' lengths.
- **Every import also writes `data/anchor/review/S03/check.html`:** each saved clip beside its sentence and romaji. Clips mapped in order are checked by count and length only. The sentences are about the same length, so if a stray sound and a missing sentence cancel out and nobody reported them, the clips in between sit one sentence off and nothing shows it. Play a few clips along the list, more if the speaker mentioned any slip.
- **Planned: a flag for your ears only.** Once local speech recognition exists, it may flag one thing: that a clip matches a neighbouring sentence better than its own. It never drops or relabels a clip. You listen and decide, and every change is logged. Only you listen to speakers' clips.
- Each sentence in the review comes with a romaji reading. It is machine-made and can be wrong for names and numbers.

## Messages for speakers

These texts are drafts: a native speaker has to check the Japanese. The romaji is a transliteration written out line by line, not the output of a dictionary tool.

### With the link (route 1)

```text
録音用のリンクです。iPhoneのSafariで開いてください（LINEの中で開いた場合は、メニューから「Safariで開く」を選んでください）。
このリンクはあなた専用なので、他の人には送らないでください。
10〜15分ほどかかります。途中でやめても、同じリンクから続きができます。
```

| Japanese | Romaji | English |
|---|---|---|
| 録音用のリンクです。iPhoneのSafariで開いてください | Rokuon-yō no rinku desu. iPhone no Safari de hiraite kudasai | Here is the recording link. Please open it in Safari on your iPhone |
| （LINEの中で開いた場合は、メニューから「Safariで開く」を選んでください）。 | (LINE no naka de hiraita baai wa, menyū kara "Safari de hiraku" o erande kudasai). | (if it opened inside LINE, choose "Open in Safari" from the menu). |
| このリンクはあなた専用なので、他の人には送らないでください。 | Kono rinku wa anata sen'yō na node, hoka no hito ni wa okuranaide kudasai. | This link is only for you, so please don't send it to anyone else. |
| 10〜15分ほどかかります。 | Juppun kara jūgofun hodo kakarimasu. | It takes about 10 to 15 minutes. |
| 途中でやめても、同じリンクから続きができます。 | Tochū de yamete mo, onaji rinku kara tsuzuki ga dekimasu. | If you stop partway, you can carry on from the same link. |

### With the numbered list (route 2)

```text
ボイスメモで録音する場合のお願いです。
1. 送ったリストの文を、番号順に読んでください。番号は読まなくて大丈夫です。
2. 文と文のあいだは、2秒ほど空けてください。
3. 読み間違えたら、少し待ってから、その文をもう一度読んでください。あとで番号を教えてください。
4. 不自然で読みにくい文は飛ばしてかまいません。飛ばした番号を教えてください。
5. 録音が終わったら、ボイスメモのファイルをそのまま送ってください（共有 → LINE）。機種名も教えてもらえると助かります。
```

| Japanese | Romaji | English |
|---|---|---|
| ボイスメモで録音する場合のお願いです。 | Boisu memo de rokuon suru baai no onegai desu. | If you record with Voice Memos, please do the following. |
| 1. 送ったリストの文を、番号順に読んでください。番号は読まなくて大丈夫です。 | Ichi. Okutta risuto no bun o, bangō-jun ni yonde kudasai. Bangō wa yomanakute daijōbu desu. | 1. Read the sentences on the list I sent, in order. You don't need to read the numbers. |
| 2. 文と文のあいだは、2秒ほど空けてください。 | Ni. Bun to bun no aida wa, ni-byō hodo akete kudasai. | 2. Leave about two seconds between sentences. |
| 3. 読み間違えたら、少し待ってから、その文をもう一度読んでください。あとで番号を教えてください。 | San. Yomimachigaetara, sukoshi matte kara, sono bun o mō ichido yonde kudasai. Ato de bangō o oshiete kudasai. | 3. If you misread one, wait a moment and read that sentence again. Tell me its number afterwards. |
| 4. 不自然で読みにくい文は飛ばしてかまいません。飛ばした番号を教えてください。 | Yon. Fushizen de yominikui bun wa tobashite kamaimasen. Tobashita bangō o oshiete kudasai. | 4. You may skip a sentence that is unnatural and hard to read. Tell me the numbers you skipped. |
| 5. 録音が終わったら、ボイスメモのファイルをそのまま送ってください（共有 → LINE）。 | Go. Rokuon ga owattara, boisu memo no fairu o sono mama okutte kudasai (kyōyū → LINE). | 5. When you finish, send the Voice Memo file as it is (Share → LINE). |
| 機種名も教えてもらえると助かります。 | Kishumei mo oshiete moraeru to tasukarimasu. | It would help if you also told me your phone model. |

A misread sentence read twice gives one clip more than the list has, so that memo goes through the by-ear review. That is expected.

## The page's own text

Everything a speaker sees in `page.html`, for the native-speaker check.

| Japanese | Romaji | English |
|---|---|---|
| 音声録音 | Onsei rokuon | Voice recording |
| 静かな場所で、ふだん話すように読んでください。 | Shizuka na basho de, fudan hanasu yō ni yonde kudasai. | In a quiet place, please read the way you normally speak. |
| 文がひとつずつ表示されます。「録音」を押して読み、読み終わったら「停止」を押してください。 | Bun ga hitotsu zutsu hyōji saremasu. "Rokuon" o oshite yomi, yomiowattara "Teishi" o oshite kudasai. | Sentences appear one at a time. Press "Record" and read; when you finish, press "Stop". |
| 不自然で読みにくい文は「スキップ」してかまいません。 | Fushizen de yominikui bun wa "Sukippu" shite kamaimasen. | You may "Skip" a sentence that is unnatural and hard to read. |
| LINEなどのアプリの中で開いている場合は、メニューから「Safariで開く」を選んでください。 | LINE nado no apuri no naka de hiraite iru baai wa, menyū kara "Safari de hiraku" o erande kudasai. | If this opened inside an app such as LINE, choose "Open in Safari" from the menu. |
| はじめる | Hajimeru | Start |
| 録音 / 停止 / もう一度 | Rokuon / Teishi / Mō ichido | Record / Stop / Again |
| 次へ / 前へ / スキップ | Tsugi e / Mae e / Sukippu | Next / Back / Skip |
| 送信中… | Sōshin-chū… | Sending… |
| 送信できませんでした。電波を確認して、もう一度「次へ」を押してください。 | Sōshin dekimasen deshita. Denpa o kakunin shite, mō ichido "Tsugi e" o oshite kudasai. | Couldn't send. Check your signal and press "Next" again. |
| 音が小さいようです。もう一度録音しますか？（このまま進んでもかまいません） | Oto ga chiisai yō desu. Mō ichido rokuon shimasu ka? (Kono mama susunde mo kamaimasen) | It sounds quiet. Record again? (You may also go on as it is.) |
| 音が割れているようです。少し離れてもう一度お願いします。（このまま進んでもかまいません） | Oto ga warete iru yō desu. Sukoshi hanarete mō ichido onegai shimasu. (Kono mama susunde mo kamaimasen) | It sounds distorted. Please move back a little and try again. (You may also go on as it is.) |
| 30秒で自動的に止まりました。 | Sanjū-byō de jidōteki ni tomarimashita. | It stopped by itself after 30 seconds. |
| 録音できませんでした。もう一度「録音」を押してください。 | Rokuon dekimasen deshita. Mō ichido "Rokuon" o oshite kudasai. | Nothing was recorded. Please press "Record" again. |
| マイクを使えません。Safariの設定でマイクを許可してから、ページを開き直してください。 | Maiku o tsukaemasen. Safari no settei de maiku o kyoka shite kara, pēji o hirakinaoshite kudasai. | The microphone can't be used. Allow the microphone in Safari's settings, then open the page again. |
| このブラウザでは録音できません。iPhoneのSafariで開いてください。 | Kono burauza de wa rokuon dekimasen. iPhone no Safari de hiraite kudasai. | This browser can't record. Please open it in Safari on an iPhone. |
| ここまでありがとうございました。あと50文、読んでいただけますか？（任意です） | Koko made arigatō gozaimashita. Ato gojū-bun, yonde itadakemasu ka? (Nin'i desu) | Thank you for getting this far. Would you read 50 more? (It's optional.) |
| はい / ここで終わる | Hai / Koko de owaru | Yes / Finish here |
| すべて終わりました。ありがとうございました！このページは閉じてかまいません。 | Subete owarimashita. Arigatō gozaimashita! Kono pēji wa tojite kamaimasen. | All done. Thank you very much! You can close this page. |
| このリンクは使えません。 | Kono rinku wa tsukaemasen. | This link can't be used. |

## iPhone try-out checklist

With the S00 link, on an iPhone, away from your home Wi-Fi if you can (mobile data):

- [ ] The link opens the page. Tapped inside LINE, it opens in Safari, not LINE's own browser.
- [ ] "はじめる" (*hajimeru*, start) asks for the microphone once, and the level bar moves when you speak.
- [ ] Record, stop, listen to the take, and "次へ" (*tsugi e*, next) moves on. The clip appears on the Mac in `recordings/S00/`.
- [ ] "もう一度" (*mō ichido*, again) replaces the take.
- [ ] "スキップ" (*sukippu*, skip) and "前へ" (*mae e*, back) work.
- [ ] Reload the page in the middle: it carries on at the first sentence not yet done.
- [ ] Lock the phone during a take, then unlock: what happens?
- [ ] After the fifth sentence it offers more; both answers work.
- [ ] With AirPods or another headset connected: a take still uploads.
- [ ] Take a phone call or switch to another app in the middle, then come back: the next take records and is not empty.
- [ ] Go back to a sentence already recorded: "次へ" (*tsugi e*, next) moves on without recording it again.
- [ ] `python3 recorder.py status` on the Mac shows the counts, and `format` says `wav`.
- [ ] Play one clip on the Mac: it sounds clear, with nothing cut off at the start or end.
- [ ] `python3 recorder.py revoke S00`: the link now says it can't be used.
- [ ] After stopping, `tailscale funnel status` lists nothing.

If something failed or looked odd, the first lines of `recordings/S00/session_log.jsonl` show what happened (the file holds no token and no name).
