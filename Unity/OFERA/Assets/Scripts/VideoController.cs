using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Video;
using TMPro;

[System.Serializable]
public class ClipEntry
{
    public VideoClip clip;
    [TextArea] public string text;
    public bool useTimeLimit = false;
    [Min(0f)] public float timeLimitSeconds = 3f;
}

public class VideoController : MonoBehaviour
{
    [Header("Inspector: Data")]
    public List<ClipEntry> entries = new List<ClipEntry>();
    public VideoPlayer videoPlayer;
    public TMP_Text clipNameText;
    public TextMeshProUGUI timeTMP;

    [Header("Playback Controls")]
    public bool continuousPlay = true;
    public bool loop = false;
    public bool timeLimitMode = false;
    public bool nextClipTrigger = false;

    [Header("State")]
    [SerializeField] private int currentIndex = 0;
    [SerializeField] private bool isSequenceRunning = false;
    [SerializeField] private bool isClipRunning = false;

    private Coroutine playSequenceCo;
    private Coroutine playSingleCo;

    [SerializeField] private float _timer = 0f;
    [SerializeField] private float _currentDuration = 0f;

    void Awake()
    {
        if (videoPlayer == null)
        {
            videoPlayer = GetComponent<VideoPlayer>();
        }

        videoPlayer.playOnAwake = false;
        videoPlayer.waitForFirstFrame = true;
        videoPlayer.skipOnDrop = false;
        videoPlayer.audioOutputMode = VideoAudioOutputMode.Direct;

        videoPlayer.errorReceived += (vp, msg) =>
        {
            Debug.LogError($"[VideoPlayer] Error: {msg}");
        };
    }

    void Update()
    {
        if (nextClipTrigger)
        {
            if (!continuousPlay && !timeLimitMode)
            {
                NextClip();
            }
            nextClipTrigger = false;
        }

        if (!continuousPlay)
        {
            videoPlayer.isLooping = loop;
        }
        else
        {
            videoPlayer.isLooping = false;
        }

        bool showTimer = false;
        if (timeLimitMode && isClipRunning && entries.Count > 0)
        {
            var entry = entries[Mathf.Clamp(currentIndex, 0, entries.Count - 1)];
            if (entry.useTimeLimit && _currentDuration > 0f && videoPlayer.isPlaying)
            {
                _timer += Time.deltaTime;
                showTimer = true;
            }
        }
        UpdateTimeUI(showTimer);
    }


    public void StartPlayback()
    {
        StopAllPlayback();

        videoPlayer.gameObject.SetActive(true);
        clipNameText.gameObject.SetActive(true);

        if (timeTMP != null)
        {
            timeTMP.gameObject.SetActive(true);
        }

        if (entries == null || entries.Count == 0)
        {
            Debug.LogWarning("[VideoController] No clips are configured.");
            UpdateTimeUI(false);
            return;
        }

        if (continuousPlay)
        {
            playSequenceCo = StartCoroutine(PlayAllInSequenceFrom(currentIndex));
        }
        else
        {
            playSingleCo = StartCoroutine(PlayCurrentSingleMode());
        }
    }

    public void StopAllPlayback()
    {
        if (playSequenceCo != null) StopCoroutine(playSequenceCo);
        if (playSingleCo != null) StopCoroutine(playSingleCo);
        playSequenceCo = null;
        playSingleCo = null;

        isSequenceRunning = false;
        isClipRunning = false;

        if (videoPlayer != null)
        {
            videoPlayer.Stop();
        }

        _timer = 0f;
        _currentDuration = 0f;
        UpdateTimeUI(false);

        videoPlayer.gameObject.SetActive(false);
        clipNameText.gameObject.SetActive(false);
        if (timeTMP != null)
        {
            timeTMP.gameObject.SetActive(false);
        }
    }

    public void NextClip()
    {
        if (continuousPlay) return;
        if (timeLimitMode) return;

        int next = currentIndex + 1;
        if (next >= entries.Count)
        {
            Debug.Log("[VideoController] Already at the last clip.");
            return;
        }

        currentIndex = next;

        if (isClipRunning)
        {
            if (playSingleCo != null) StopCoroutine(playSingleCo);
            playSingleCo = StartCoroutine(PlayCurrentSingleMode());
        }
        else
        {
            PrepareAndPlay(entries[currentIndex]).Run(this);
        }
    }

    public void PreviousClip()
    {
        if (continuousPlay) return;
        if (timeLimitMode) return;

        int prev = currentIndex - 1;
        if (prev < 0)
        {
            Debug.Log("[VideoController] Already at the first clip.");
            return;
        }

        currentIndex = prev;

        if (isClipRunning)
        {
            if (playSingleCo != null) StopCoroutine(playSingleCo);
            playSingleCo = StartCoroutine(PlayCurrentSingleMode());
        }
        else
        {
            PrepareAndPlay(entries[currentIndex]).Run(this);
        }
    }


    private IEnumerator PlayAllInSequenceFrom(int startIndex)
    {
        isSequenceRunning = true;

        for (int i = Mathf.Max(0, startIndex); i < entries.Count; i++)
        {
            currentIndex = i;
            var entry = entries[i];

            videoPlayer.isLooping = false;

            yield return PrepareAndPlay(entry);

            if (timeLimitMode && entry.useTimeLimit)
            {
                double limit = GetEffectiveLimitSeconds(entry);
                yield return WaitTimeLimitOrStop(limit);
            }
            else
            {
                yield return WaitUntilClipEnds();
            }
        }

        isSequenceRunning = false;
        isClipRunning = false;

        _currentDuration = 0f;
        _timer = 0f;
        UpdateTimeUI(false);
    }

    private IEnumerator PlayCurrentSingleMode()
    {
        isClipRunning = true;
        var entry = entries[Mathf.Clamp(currentIndex, 0, entries.Count - 1)];

        videoPlayer.isLooping = loop;

        yield return PrepareAndPlay(entry);

        if (timeLimitMode && entry.useTimeLimit)
        {
            double limit = GetEffectiveLimitSeconds(entry);
            yield return WaitTimeLimitOrStop(limit);

            int next = currentIndex + 1;
            if (next < entries.Count)
            {
                currentIndex = next;
                if (playSingleCo != null) StopCoroutine(playSingleCo);
                playSingleCo = StartCoroutine(PlayCurrentSingleMode());
                yield break;
            }
            else
            {
                isClipRunning = false;
                _currentDuration = 0f;
                _timer = 0f;
                UpdateTimeUI(false);
                yield break;
            }
        }
        else
        {
            if (!loop)
            {
                yield return WaitUntilClipEnds();
                isClipRunning = false;
                _currentDuration = 0f;
                _timer = 0f;
                UpdateTimeUI(false);
            }
            else
            {
                isClipRunning = false;
                _currentDuration = 0f;
                _timer = 0f;
                UpdateTimeUI(false);
            }
        }
    }

    private IEnumerator PrepareAndPlay(ClipEntry entry)
    {
        if (clipNameText != null)
        {
            string label = (!string.IsNullOrEmpty(entry.text)) ? entry.text :
                           (entry.clip != null ? entry.clip.name : "(No Clip)");
            clipNameText.text = label;
        }

        videoPlayer.Stop();
        videoPlayer.clip = entry.clip;
        videoPlayer.time = 0;
        videoPlayer.frame = 0;

        videoPlayer.Prepare();
        yield return new WaitUntil(() => videoPlayer.isPrepared);

        videoPlayer.Play();
        yield return new WaitUntil(() => videoPlayer.isPlaying);

        _timer = 0f;
        _currentDuration = (timeLimitMode && entry.useTimeLimit)
            ? (float)GetEffectiveLimitSeconds(entry)
            : 0f;
        UpdateTimeUI(_currentDuration > 0f);
    }

    private IEnumerator WaitUntilClipEnds()
    {
        bool finished = false;
        VideoPlayer.EventHandler handler = null;
        handler = (VideoPlayer vp) => { finished = true; };

        videoPlayer.loopPointReached += handler;

        double timeout = Time.timeAsDouble + (videoPlayer.clip != null ? videoPlayer.clip.length : 10.0) + 2.0;

        while (!finished && Time.timeAsDouble < timeout)
        {
            yield return null;
        }

        videoPlayer.loopPointReached -= handler;
    }

    private IEnumerator WaitTimeLimitOrStop(double seconds)
    {
        float target = Mathf.Max(0f, (float)seconds);

        while (_timer < target)
        {
            yield return null;
        }

        videoPlayer.Stop();

        _currentDuration = 0f;
        _timer = 0f;
        UpdateTimeUI(false);
    }

    private double GetEffectiveLimitSeconds(ClipEntry entry)
    {
        if (entry.timeLimitSeconds > 0f) return entry.timeLimitSeconds;
        if (entry.clip != null && entry.clip.length > 0.0) return entry.clip.length;
        return 3.0;
    }


    public void ReloadCurrent()
    {
        if (entries.Count == 0) return;

        if (continuousPlay)
        {
            StartPlayback();
        }
        else
        {
            if (playSingleCo != null) StopCoroutine(playSingleCo);
            playSingleCo = StartCoroutine(PlayCurrentSingleMode());
        }
    }

    public void JumpTo(int index)
    {
        if (index < 0 || index >= entries.Count) return;
        currentIndex = index;

        if (!continuousPlay)
        {
            if (playSingleCo != null) StopCoroutine(playSingleCo);
            playSingleCo = StartCoroutine(PlayCurrentSingleMode());
        }
        else
        {
            StartPlayback();
        }
    }

    private void UpdateTimeUI(bool show)
    {
        if (timeTMP == null)
            return;

        if (!show || _currentDuration <= 0f)
        {
            timeTMP.text = "";
            return;
        }

        float remain = Mathf.Max(0f, _currentDuration - _timer);
        timeTMP.text = remain.ToString("0.00");
    }
}

static class CoroutineExt
{
    public static void Run(this IEnumerator co, MonoBehaviour host)
    {
        if (co != null) host.StartCoroutine(co);
    }
}
