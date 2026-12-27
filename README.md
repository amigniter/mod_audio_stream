# mod_audio_stream

**Production-grade WebSocket audio streaming for FreeSWITCH.**

**Public Edition v1.2.0** · AGPL-3.0-only with FreeSWITCH linking exception

Streams real-time audio from FreeSWITCH to external WebSocket endpoints with correct lifecycle management, thread safety and predictable memory usage.

## What's new in v1.2.0

- Outbound audio formats: PCM16, G.711 PCMU/PCMA and raw Opus.
- PCM16 sample rates from 8 to 64 kHz, in 8 kHz steps.
- Per-stream JSON statistics via `uuid_audio_stream <uuid> stats`.
- Configurable WebSocket connection timeout and missed-pong limit.
- Optional Opus encoding with configurable bitrate (`-DUSE_OPUS=ON`).

PCM16 and 20 ms buffering remain the defaults.

[Audio formats](#outbound-audio-format) · [Streaming statistics](#streaming-statistics) · [Build instructions](#building)

### Building a Realtime Voice AI Application?

Go beyond audio streaming with our self-hosted Realtime Voice AI solutions.

| **mod_realtime_ai** | **sip_realtime_ai** |
| :--- | :--- |
| Native Voice AI for FreeSWITCH | Standalone SIP, WebRTC & WebSocket Gateway |
| Direct speech-to-speech AI integration. No external WebSocket proxy required. | Connect PBXs, SIP endpoints, browsers and custom applications directly to AI providers. |
| OpenAI, Gemini, ElevenLabs, Azure, Grok | OpenAI, Gemini, ElevenLabs, Azure, Grok, Custom WS/WSS |
| Per-call API, full-duplex audio, barge-in | Opus, G.711, Lua 5.4, WebSocket control, live AI switching, recording and failover |
| **[Explore product →](https://modrealtime.ai/mod-realtime-ai)** | **[Explore product →](https://modrealtime.ai/sip-realtime-ai)** |

**Free Community Editions · Self-hosted · Production-ready**

### Editions

This repository contains the open-source, unidirectional Public Edition of `mod_audio_stream`.

The separate bidirectional edition adds continuous return-audio playback, bridged-call mixing, Named Pipe audio output and other production features. It is available as prebuilt Community Edition and commercially licensed binaries.

Starting with v1.2.0, public source releases use `public-v*` tags and commercial binary releases use `commercial-v*` tags. GitHub's automatically generated source archives contain the public source, not the commercial source.

- [GitHub releases](https://github.com/amigniter/mod_audio_stream/releases)
- [Binary downloads](https://modrealtime.ai/downloads)
- [Contact](mailto:amsoftswitch@gmail.com)

### About

- The purpose of `mod_audio_stream` is to provide a simple, low-dependency yet effective module for streaming audio and receiving responses from a websocket server.
- Introduced [libwsc](https://github.com/amigniter/libwsc), our in-house, **RFC-6455 compliant** websocket client developed specifically for `mod_audio_stream`.
  - Replaces [ixwebsocket](https://machinezone.github.io/IXWebSocket/), which served us well for the past few years. `libwsc` is libevent-based, extremely lightweight, and optimized for low-latency audio streaming.
- This module was inspired by mod_audio_fork.

## Installation

### Official APT Repository

Prebuilt Community Edition packages of the bidirectional module for Debian 12
(Bookworm) and Debian 13 (Trixie) are available from the official ModRealtime APT
repository. These binaries are separate from the open-source Public Edition
documented here. To build the Public Edition v1.2.0, follow the source build
instructions below.

FreeSWITCH must be installed from the official SignalWire FreeSWITCH
APT repository.

Add the ModRealtime repository signing key:

```bash
curl -fsSL https://packages.modrealtime.ai/modrealtime-archive-keyring.gpg \
  | sudo tee /usr/share/keyrings/modrealtime-archive-keyring.gpg >/dev/null
```

Add the repository for your Debian release:

```bash
. /etc/os-release

echo "deb [signed-by=/usr/share/keyrings/modrealtime-archive-keyring.gpg] https://packages.modrealtime.ai ${VERSION_CODENAME} main" \
  | sudo tee /etc/apt/sources.list.d/modrealtime.list

sudo apt update
```

Install `mod_audio_stream`:
```bash
sudo apt install mod-audio-stream
```

### Dependencies
It requires `libfreeswitch-dev`, `libssl-dev`, `zlib1g-dev`, `libevent-dev` and `libspeexdsp-dev` on Debian/Ubuntu which are regular packages for Freeswitch installation. Optional Opus encoding requires `libopus-dev`.
### Building
After cloning please execute: **git submodule init** and **git submodule update** to initialize the submodule.
#### Custom path
If you built FreeSWITCH from source, eq. install dir is /usr/local/freeswitch, add path to pkgconfig:
```
export PKG_CONFIG_PATH=/usr/local/freeswitch/lib/pkgconfig
```
To build the module, from the cloned repository:
```
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make
sudo make install
```
**TLS** is `OFF` by default. To build with TLS support add `-DUSE_TLS=ON` to cmake line.

**Opus** is optional. Install `libopus-dev` and add `-DUSE_OPUS=ON` to enable outbound Opus encoding.

#### DEB Package
To build DEB package after making the module:
```
cpack -G DEB
```
Debian package will be placed in root directory `_packages` folder.

## Scripted Build & Installation

```
sudo apt-get -y install git \
    && cd /usr/src/ \
    && git clone https://github.com/amigniter/mod_audio_stream.git \
    && cd mod_audio_stream \
    && sudo bash ./build-mod-audio-stream.sh
```

### Channel variables
The following channel variables can be used to fine tune websocket connection and also configure mod_audio_stream logging:

| Variable                               | Description                                             | Default |
| -------------------------------------- | ------------------------------------------------------- | ------- |
| STREAM_MESSAGE_DEFLATE                 | true or 1, disables per message deflate                 | off     |
| STREAM_HEART_BEAT                      | number of seconds, interval to send the heart beat      | off     |
| STREAM_CONNECTION_TIMEOUT              | Connection timeout in seconds (0–3600; 0 disables)      | 1       |
| STREAM_MAX_MISSED_PONGS                 | Maximum unanswered pings (1–100)                           | 2       |
| STREAM_SUPPRESS_LOG                    | true or 1, suppresses printing to log                   | off     |
| STREAM_BUFFER_SIZE                     | buffer duration in milliseconds, divisible by 20        | 20      |
| STREAM_AUDIO_FORMAT                     | Outbound audio format: `pcm16`, `pcmu`, `pcma`, or `opus` | pcm16   |
| STREAM_OPUS_BITRATE                      | Opus target bitrate in bit/s (6000–256000)             | 24000 mono / 48000 stereo |
| STREAM_EXTRA_HEADERS                   | JSON object for additional headers in string format     | none    |
| ~~STREAM_NO_RECONNECT~~                    | true or 1, disables automatic websocket reconnection    | off     |
| STREAM_TLS_CA_FILE                     | CA cert or bundle, or the special values SYSTEM or NONE | SYSTEM  |
| STREAM_TLS_KEY_FILE                    | optional client key for WSS connections                 | none    |
| STREAM_TLS_CERT_FILE                   | optional client cert for WSS connections                | none    |
| STREAM_TLS_DISABLE_HOSTNAME_VALIDATION | true or 1 disable hostname check in WSS connections     | false   |

- Per message deflate compression option is enabled by default. It can lead to a very nice bandwidth savings. To disable it set the channel var to `true|1`.
- Heart beat, sent every xx seconds when there is no traffic to make sure that load balancers do not kill an idle connection.
- Connection timeout controls the WebSocket connection/handshake timer. A value of `0` disables this timer.
- Maximum missed pongs applies only when `STREAM_HEART_BEAT` is enabled. Invalid timeout or missed-pong values fall back to the defaults with a warning. Set these variables before starting the stream.
- Suppress parameter is omitted by default(false). All the responses from websocket server will be printed to the log. Not to flood the log you can suppress it by setting the value to `true|1`. Events are fired still, it only affects printing to the log.
- `STREAM_BUFFER_SIZE` sets the PCM buffer duration in milliseconds (default 20 ms). A 100 ms buffer produces a single PCM16 or G.711 chunk, or five separate 20 ms Opus packets.
- Extra headers should be a JSON object with key-value pairs representing additional HTTP headers. Each key should be a header name, and its corresponding value should be a string.
  ```json
  {
      "Header1": "Value1",
      "Header2": "Value2",
      "Header3": "Value3"
  }
  ```
- ~~Websocket automatic reconnection is on by default. To disable it set this channel variable to true or 1.~~
  - libwsc does not support automatic reconnection.
- TLS (for WSS) options can be fine tuned with the `STREAM_TLS_*` channel variables:
  - `STREAM_TLS_CA_FILE` the ca certificate (or certificate bundle) file. By default is `SYSTEM` which means use the system defaults.
Can be `NONE` which result in no peer verification.
  - `STREAM_TLS_CERT_FILE` optional client tls certificate file sent to the server.
  - `STREAM_TLS_KEY_FILE` optional client tls key file for the given certificate.
  - `STREAM_TLS_DISABLE_HOSTNAME_VALIDATION` if `true`, disables the check of the hostname against the peer server certificate.
Defaults to `false`, which enforces hostname match with the peer certificate.

## API

### Commands
The freeswitch module exposes the following API commands:

```
uuid_audio_stream <uuid> start <wss-url> <mix-type> <sampling-rate> <metadata>
```
Attaches a media bug and starts streaming binary audio to the websocket server (PCM16 by default). The default output sample rate is 8 kHz. Audio is resampled when the requested rate differs from the FreeSWITCH media rate.
- `uuid` - Freeswitch channel unique id
- `wss-url` - websocket url `ws://` or `wss://`
- `mix-type` - choice of 
  - "mono" - single channel containing caller's audio
  - "mixed" - single channel containing both caller and callee audio
  - "stereo" - two channels with caller audio in one and callee audio in the other.
- `sampling-rate` - output rate (optional; default `8k`). Supported values:

  | kHz alias | Numeric Hz | PCM16 mono bytes per 20 ms |
  | --- | ---: | ---: |
  | `8k` | `8000` | 320 |
  | `16k` | `16000` | 640 |
  | `24k` | `24000` | 960 |
  | `32k` | `32000` | 1280 |
  | `40k` | `40000` | 1600 |
  | `48k` | `48000` | 1920 |
  | `56k` | `56000` | 2240 |
  | `64k` | `64000` | 2560 |

  Rates must be positive multiples of 8000 Hz, between 8000 and 64000 Hz.
  The `k` suffix is case-insensitive. Invalid rates are rejected before
  attaching the media bug. G.711 requires 8 kHz; Opus supports 8, 16, 24 and 48 kHz.
- `metadata` - (optional) a valid `utf-8` text to send. It will be sent the first before audio streaming starts.

```
uuid_audio_stream <uuid> send_text <metadata>
```
Sends a text to the websocket server. Requires a valid `utf-8` text.

```
uuid_audio_stream <uuid> stop <metadata>
```
Stops audio stream and closes websocket connection. If _metadata_ is provided it will be sent before the connection is closed.

```
uuid_audio_stream <uuid> pause
```
Pauses audio stream

```
uuid_audio_stream <uuid> resume
```
Resumes audio stream

### Outbound audio format

Set the channel variable `STREAM_AUDIO_FORMAT` before starting the stream:

```
uuid_setvar <uuid> STREAM_AUDIO_FORMAT pcmu
uuid_audio_stream <uuid> start ws://127.0.0.1:8765 mono 8k
```

| Format | Sample rate | Mono bytes per 20 ms | Mono bitrate |
| --- | --- | ---: | ---: |
| `pcm16` (default) | Any supported rate | 320 at 8 kHz | 128 kbit/s at 8 kHz |
| `pcmu` (G.711 mu-law) | 8 kHz only | 160 | 64 kbit/s |
| `pcma` (G.711 A-law) | 8 kHz only | 160 | 64 kbit/s |
| `opus` | 8, 16, 24, 48 kHz | Variable | 24 kbit/s target by default |

Audio is captured, resampled and buffered as PCM16. G.711 and Opus encoding
take place immediately before WebSocket submission. Binary messages contain
raw audio payloads, not WAV, RTP, Base64 or JSON. Mono and mixed are single-channel;
stereo preserves both channels (interleaved samples for PCM16 and G.711).
The receiver must know the configured format and channel count. No format negotiation or custom header is added.

The format is fixed when a stream starts. To change it, stop the stream,
set the channel variable and start again. Unset or empty means PCM16.
Format names are case-insensitive. Unknown formats and G.711 rates other
than 8 kHz are rejected at startup.

#### Opus

Build with `-DUSE_OPUS=ON` and start a stream:

```
uuid_setvar <uuid> STREAM_AUDIO_FORMAT opus
uuid_setvar <uuid> STREAM_OPUS_BITRATE 24000
uuid_audio_stream <uuid> start wss://example.com/audio mono 24k
```

Each binary message contains one raw 20 ms Opus packet (no RTP, Ogg, WAV or custom header).
The existing PCM16 buffer remains in use. With `STREAM_BUFFER_SIZE=100`, five separate
Opus packets are submitted per complete buffer. Mono, mixed and stereo are supported.
The receiver must know the format and channel count; an Opus decoder may use a
supported output sample rate independently of the encoder's input sample rate.
Opus is encoded using VBR; packet sizes vary. The default target is 24 kbit/s
for mono/mixed and 48 kbit/s for stereo. Invalid bitrate settings fall back to the default.
If Opus support is not compiled in, selecting `opus` fails at startup.

### Streaming statistics

```
uuid_audio_stream <uuid> stats
```

Returns a JSON snapshot for an active or paused stream:

```json
{
  "state": "active",
  "websocket_connected": true,
  "audio_ready": true,
  "sample_rate": 8000,
  "channels": 1,
  "format": "pcm16",
  "buffer_ms": 20,
  "duration_ms": 10000,
  "audio": {
    "chunks_prepared": 500,
    "bytes_prepared": 160000,
    "chunks_queued": 498,
    "bytes_queued": 159360,
    "chunks_not_ready": 2,
    "bytes_not_ready": 640,
    "chunks_rejected": 0,
    "bytes_rejected": 0
  }
}
```

- `duration_ms` is elapsed monotonic time since stream creation, including paused time.
- `buffer_ms` is the configured PCM buffer duration (20 ms by default); Opus packets are always 20 ms.
- `websocket_connected` and `audio_ready` report the current WebSocket and audio gate state.
- `prepared` counts non-empty PCM16/G.711 chunks or complete 20 ms Opus frames after resampling and buffering.
- `queued` counts chunks accepted by libwsc, not bytes confirmed as delivered to the remote peer.
- `not_ready` counts prepared chunks skipped because the WebSocket/audio gate was not ready.
- `rejected` counts prepared chunks that failed encoding (malformed PCM input) or for which libwsc returned a failed send submission.
- Byte counters measure the selected format's raw binary payload bytes (intended payload size for chunks not queued), excluding WebSocket headers, compression and TLS overhead. The `format` field identifies the selected format. For Opus, frames skipped before encoding and encoding failures contribute zero bytes because no encoded payload exists.

Counters reset when a new stream is created. Paused audio, media-bug samples
skipped before chunk preparation, and incomplete buffered chunks are not counted.
Snapshots are best-effort during concurrent streaming; individual counters may
be sampled at slightly different instants. The API returns an error when no
stream is active or paused.

## Events
Module will generate the following event types:
- `mod_audio_stream::json`
- `mod_audio_stream::connect`
- `mod_audio_stream::disconnect`
- `mod_audio_stream::error`
- `mod_audio_stream::play`

### response
Message received from websocket endpoint. Json expected, but it contains whatever the websocket server's response is.
#### Freeswitch event generated
**Name**: mod_audio_stream::json
**Body**: WebSocket server response

### connect
Successfully connected to websocket server.
#### Freeswitch event generated
**Name**: mod_audio_stream::connect
**Body**: JSON
```json
{
	"status": "connected"
}
```

### disconnect
Disconnected from websocket server.
#### Freeswitch event generated
**Name**: mod_audio_stream::disconnect
**Body**: JSON
```json
{
	"status": "disconnected",
	"message": {
		"code": 1000,
		"reason": "Normal closure"
	}
}
```
- code: `<int>`
- reason: `<string>`

### error
There is an error with the connection. Multiple fields will be available on the event to describe the error.
#### Freeswitch event generated
**Name**: mod_audio_stream::error
**Body**: JSON
```json
{
	"status": "error",
	"message": {
		"code": 1,
		"error": "String explaining the error"
	}
}
```
- code: `<int>`
- error: `<string>`

#### Possible `code` values

| Code | Enum Name             | Meaning                                              |
|:----:|:----------------------|:-----------------------------------------------------|
| 1    | `IO`                  | I/O error when reading/writing sockets               |
| 2    | `INVALID_HEADER`      | Server sent a malformed WebSocket header             |
| 3    | `SERVER_MASKED`       | Server frames were masked (not allowed by spec)      |
| 4    | `NOT_SUPPORTED`       | Requested feature (e.g. extension) not supported     |
| 5    | `PING_TIMEOUT`        | No PONG received within timeout                      |
| 6    | `CONNECT_FAILED`      | TCP connection or DNS lookup failed                  |
| 7    | `TLS_INIT_FAILED`     | Couldn't initialize SSL/TLS context                  |
| 8    | `SSL_HANDSHAKE_FAILED`| SSL/TLS handshake with server failed                 |
| 9    | `SSL_ERROR`           | Generic OpenSSL error (certificate, cipher, etc.)    |
| 10   | `TIMEOUT`             | Timeout                                              |
| 11   | `PROTOCOL`            | WebSocket protocol error                             |


### play
**Name**: mod_audio_stream::play
**Body**: JSON

The WebSocket server may return a JSON object containing base64-encoded audio.
The Public Edition writes the audio to a temporary file and emits a playback
event with its path; it does not automatically stream return audio into the call.
To use this feature, the response must follow the format:
```json
{
  "type": "streamAudio",
  "data": {
    "audioDataType": "raw",
    "sampleRate": 8000,
    "audioData": "base64 encoded audio"
  }
}
```
- audioDataType: `<raw|wav|mp3|ogg>`

Event generated by the module (subclass: _mod_audio_stream::play_) will be the same as the `data` element with the **file** added to it representing filePath:
```json
{
  "audioDataType": "raw",
  "sampleRate": 8000,
  "file": "/path/to/the/file"
}
```
If printing to the log is not suppressed, `response` printed to the console will look the same as the event. The original response containing base64 encoded audio is replaced because it can be quite huge.

All the files generated by this feature will reside at the temp directory and will be deleted when the session is closed.

### Ownership

Both the public and commercial editions of **mod_audio_stream** are developed entirely and owned by **AMSOFTSWITCH LTD**.

The mod_audio_stream source code contains no third-party source code or bundled third-party dependencies.
It relies only on external system and FreeSWITCH libraries, which remain subject to their respective licenses.

### License

Starting with version **1.0.1**, the Community Edition of
**mod_audio_stream** is licensed under the
**GNU Affero General Public License v3.0 (AGPL-3.0-only)**,
with an additional linking exception for FreeSWITCH.

Earlier Community Edition releases remain available under
the license terms under which they were originally released.

Commercial licensing is available separately.

See [LICENSE](LICENSE) and [LICENSE_EXCEPTION](LICENSE_EXCEPTION)
for details.
