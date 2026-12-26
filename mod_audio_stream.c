/*
 * mod_audio_stream FreeSWITCH module to stream audio to websocket and receive response
 * Copyright (C) 2026 AMSOFTSWITCH LTD
 *
 * Licensed under the GNU Affero General Public License v3.0 only.
 * See LICENSE and LICENSE_EXCEPTION for licensing terms.
 */
#include "mod_audio_stream.h"
#include "audio_streamer_glue.h"

SWITCH_MODULE_SHUTDOWN_FUNCTION(mod_audio_stream_shutdown);
SWITCH_MODULE_RUNTIME_FUNCTION(mod_audio_stream_runtime);
SWITCH_MODULE_LOAD_FUNCTION(mod_audio_stream_load);

SWITCH_MODULE_DEFINITION(mod_audio_stream, mod_audio_stream_load, mod_audio_stream_shutdown, NULL /*mod_audio_stream_runtime*/);

/* Protects only the first get-or-create of a per-session stream context. */
static switch_mutex_t *stream_context_mutex = NULL;

static const char *stream_state_name(stream_state_t state)
{
    switch (state) {
        case STREAM_STATE_IDLE: return "IDLE";
        case STREAM_STATE_STARTING: return "STARTING";
        case STREAM_STATE_ACTIVE: return "ACTIVE";
        case STREAM_STATE_PAUSED: return "PAUSED";
        case STREAM_STATE_STOPPING: return "STOPPING";
        default: return "UNKNOWN";
    }
}

static stream_context_t *get_or_create_stream_context(switch_core_session_t *session)
{
    switch_channel_t *channel = switch_core_session_get_channel(session);
    stream_context_t *ctx;

    switch_mutex_lock(stream_context_mutex);
    ctx = (stream_context_t *)switch_channel_get_private(channel, MY_STREAM_CONTEXT);
    if (!ctx) {
        ctx = (stream_context_t *)switch_core_session_alloc(session, sizeof(*ctx));
        if (ctx) {
            memset(ctx, 0, sizeof(*ctx));
            if (switch_mutex_init(&ctx->mutex, SWITCH_MUTEX_NESTED,
                                  switch_core_session_get_pool(session)) != SWITCH_STATUS_SUCCESS) {
                ctx = NULL;
            } else {
                ctx->state = STREAM_STATE_IDLE;
                switch_channel_set_private(channel, MY_STREAM_CONTEXT, ctx);
            }
        }
    }
    switch_mutex_unlock(stream_context_mutex);

    return ctx;
}

static void reset_failed_start(stream_context_t *ctx)
{
    switch_mutex_lock(ctx->mutex);
    ctx->bug = NULL;
    ctx->state = STREAM_STATE_IDLE;
    ctx->startup_failed = 0;
    switch_mutex_unlock(ctx->mutex);
}

static void responseHandler(switch_core_session_t* session, const char* eventName, const char* json) {
    switch_event_t *event;
    switch_channel_t *channel = switch_core_session_get_channel(session);
    switch_event_create_subclass(&event, SWITCH_EVENT_CUSTOM, eventName);
    switch_channel_event_set_data(channel, event);
    if (json) switch_event_add_body(event, "%s", json);
    switch_event_fire(&event);
}

static switch_bool_t capture_callback(switch_media_bug_t *bug, void *user_data, switch_abc_type_t type)
{
    switch_core_session_t *session = switch_core_media_bug_get_session(bug);
    private_t *tech_pvt = (private_t *)user_data;
    int channel_closing;

    switch (type) {
        case SWITCH_ABC_TYPE_INIT:
            break;

        case SWITCH_ABC_TYPE_CLOSE:
            {
                switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_INFO, "Got SWITCH_ABC_TYPE_CLOSE.\n");
                // Check if this is a normal channel closure or a requested closure
                const int close_requested = __atomic_load_n(&tech_pvt->close_requested, __ATOMIC_RELAXED);
                channel_closing = close_requested ? 0 : 1;
                stream_session_cleanup(session, NULL, channel_closing);
            }
            break;

        case SWITCH_ABC_TYPE_READ:
            if (__atomic_load_n(
                    &tech_pvt->close_requested,
                    __ATOMIC_RELAXED)) {
                return SWITCH_FALSE;
            }
            return stream_frame(bug);
            break;

        case SWITCH_ABC_TYPE_WRITE:
        default:
            break;
    }

    return SWITCH_TRUE;
}

static switch_status_t start_capture(switch_core_session_t *session,
                                     switch_media_bug_flag_t flags,
                                     char* wsUri,
                                     int sampling,
                                     char* metadata)
{
    switch_channel_t *channel = switch_core_session_get_channel(session);
    switch_media_bug_t *bug;
    switch_status_t status;
    switch_codec_t* read_codec;
    stream_context_t *ctx;

    void *pUserData = NULL;
    int channels = (flags & SMBF_STEREO) ? 2 : 1;

    if (switch_channel_pre_answer(channel) != SWITCH_STATUS_SUCCESS) {
        switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_ERROR, "mod_audio_stream: channel must have reached pre-answer status before calling start!\n");
        return SWITCH_STATUS_FALSE;
    }

    read_codec = switch_core_session_get_read_codec(session);

    ctx = get_or_create_stream_context(session);
    if (!ctx) {
        switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_ERROR,
                          "mod_audio_stream: failed to create stream context\n");
        return SWITCH_STATUS_FALSE;
    }

    switch_mutex_lock(ctx->mutex);
    if (ctx->state != STREAM_STATE_IDLE) {
        stream_state_t state = ctx->state;
        switch_mutex_unlock(ctx->mutex);
        switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_WARNING,
                          "mod_audio_stream: cannot start while stream state is %s\n",
                          stream_state_name(state));
        return SWITCH_STATUS_FALSE;
    }
    ctx->bug = NULL;
    ctx->state = STREAM_STATE_STARTING;
    ctx->startup_failed = 0;
    switch_mutex_unlock(ctx->mutex);

    switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_DEBUG, "calling stream_session_init.\n");
    if (SWITCH_STATUS_FALSE == stream_session_init(session, responseHandler, read_codec->implementation->actual_samples_per_second,
                                                 wsUri, sampling, channels, metadata, &pUserData)) {
        switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_ERROR, "Error initializing mod_audio_stream session.\n");
        reset_failed_start(ctx);
        return SWITCH_STATUS_FALSE;
    }

    switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_DEBUG, "adding bug.\n");
    if ((status = switch_core_media_bug_add(session, MY_BUG_NAME, NULL, capture_callback, pUserData, 0, flags, &bug)) != SWITCH_STATUS_SUCCESS) {
        stream_session_discard(pUserData);
        reset_failed_start(ctx);
        return status;
    }

    switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_DEBUG, "setting bug private data.\n");

    int startup_failed = 0;

    switch_mutex_lock(ctx->mutex);
    ctx->bug = bug;
    ctx->state = STREAM_STATE_ACTIVE;
    if (ctx->startup_failed) {
        startup_failed = 1;
    }
    switch_mutex_unlock(ctx->mutex);

    if (startup_failed) {
        switch_log_printf(
            SWITCH_CHANNEL_SESSION_LOG(session),
            SWITCH_LOG_WARNING,
            "WebSocket connection failed during stream startup.\n"
        );

        private_t *tech_pvt =
            (private_t *)switch_core_media_bug_get_user_data(bug);

        if (tech_pvt) {
            __atomic_store_n(
                &tech_pvt->close_requested,
                1,
                __ATOMIC_RELAXED
            );
        }

        switch_core_media_bug_close(&bug, SWITCH_FALSE);
        return SWITCH_STATUS_FALSE;
    }

    switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_DEBUG, "exiting start_capture.\n");
    return SWITCH_STATUS_SUCCESS;
}

static switch_status_t do_stop(switch_core_session_t *session, char* text)
{
    switch_status_t status = SWITCH_STATUS_SUCCESS;

    if (text) {
        switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_INFO, "mod_audio_stream: stop w/ final text %s\n", text);
    }
    else {
        switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_INFO, "mod_audio_stream: stop\n");
    }
    status = stream_session_cleanup(session, text, 0);

    return status;
}

static switch_status_t do_pauseresume(switch_core_session_t *session, int pause)
{
    switch_status_t status = SWITCH_STATUS_SUCCESS;

    switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_INFO, "mod_audio_stream: %s\n", pause ? "pause" : "resume");
    status = stream_session_pauseresume(session, pause);

    return status;
}

static switch_status_t send_text(switch_core_session_t *session, char* text) {
    switch_log_printf(
        SWITCH_CHANNEL_SESSION_LOG(session),
        SWITCH_LOG_INFO,
        "mod_audio_stream: sending text: %s.\n",
        text
    );

    return stream_session_send_text(session, text);
}

/* Preserve integer multiples of 8 kHz up to 64 kHz, and accept kHz aliases.
 * Bound the input before arithmetic so malformed values cannot overflow. */
static int parse_audio_sample_rate(const char *value, int *sampling)
{
    int rate = 0;
    const char *p = value;

    if (!p || !sampling || *p < '0' || *p > '9') {
        return 0;
    }

    while (*p >= '0' && *p <= '9') {
        int digit = *p - '0';
        if (rate > (64000 - digit) / 10) {
            return 0;
        }
        rate = rate * 10 + digit;
        ++p;
    }

    if ((*p == 'k' || *p == 'K') && p[1] == '\0') {
        if (rate > 64) {
            return 0;
        }
        rate *= 1000;
    } else if (*p != '\0') {
        return 0;
    }

    if (rate < 8000 || rate > 64000 || rate % 8000 != 0) {
        return 0;
    }

    *sampling = rate;
    return 1;
}

#define STREAM_API_SYNTAX "<uuid> [start | stop | send_text | pause | resume | stats | graceful-shutdown ] [wss-url | path] [mono | mixed | stereo] [8k | 16k | 24k | 32k | 40k | 48k | 56k | 64k or Hz] [metadata]"
SWITCH_STANDARD_API(stream_function)
{
    char *mycmd = NULL, *argv[6] = { 0 };
    int argc = 0;

    switch_status_t status = SWITCH_STATUS_FALSE;

    if (!zstr(cmd) && (mycmd = strdup(cmd))) {
        argc = switch_separate_string(mycmd, ' ', argv, (sizeof(argv) / sizeof(argv[0])));
    }
    assert(cmd);
    switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_DEBUG, "mod_audio_stream cmd: %s\n", cmd ? cmd : "");

    if (zstr(cmd) || argc < 2 || (0 == strcmp(argv[1], "start") && argc < 4)) {
        switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_ERROR, "Error with command %s %s %s.\n", cmd, argv[0], argv[1]);
        stream->write_function(stream, "-USAGE: %s\n", STREAM_API_SYNTAX);
        goto done;
    } else {
        switch_core_session_t *lsession = NULL;
        if ((lsession = switch_core_session_locate(argv[0]))) {
            if (!strcasecmp(argv[1], "stop")) {
                if(argc > 2 && (is_valid_utf8(argv[2]) != SWITCH_STATUS_SUCCESS)) {
                    switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_ERROR,
                                      "%s contains invalid utf8 characters\n", argv[2]);
                    switch_core_session_rwunlock(lsession);
                    goto done;
                }
                status = do_stop(lsession, argc > 2 ? argv[2] : NULL);
            } else if (!strcasecmp(argv[1], "pause")) {
                status = do_pauseresume(lsession, 1);
            } else if (!strcasecmp(argv[1], "resume")) {
                status = do_pauseresume(lsession, 0);
            } else if (!strcasecmp(argv[1], "stats")) {
                status = stream_session_stats(lsession, stream);
                if (status == SWITCH_STATUS_SUCCESS) {
                    // Return JSON only, without the generic success suffix.
                    switch_core_session_rwunlock(lsession);
                    goto done;
                }
            } else if (!strcasecmp(argv[1], "send_text")) {
                if (argc < 3) {
                    switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_ERROR,
                                      "send_text requires an argument specifying text to send\n");
                    switch_core_session_rwunlock(lsession);
                    goto done;
                }
                if(is_valid_utf8(argv[2]) != SWITCH_STATUS_SUCCESS) {
                    switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_ERROR,
                                      "%s contains invalid utf8 characters\n", argv[2]);
                    switch_core_session_rwunlock(lsession);
                    goto done;
                }
                status = send_text(lsession, argv[2]);
            } else if (!strcasecmp(argv[1], "start")) {
                //switch_channel_t *channel = switch_core_session_get_channel(lsession);
                char wsUri[MAX_WS_URI];
                int sampling = 8000;
                switch_media_bug_flag_t flags = SMBF_READ_STREAM;
                char *metadata = argc > 5 ? argv[5] : NULL;
                if(metadata && (is_valid_utf8(metadata) != SWITCH_STATUS_SUCCESS)) {
                    switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_ERROR,
                                      "%s contains invalid utf8 characters\n", metadata);
                    switch_core_session_rwunlock(lsession);
                    goto done;
                }
                if (0 == strcmp(argv[3], "mixed")) {
                    flags |= SMBF_WRITE_STREAM;
                } else if (0 == strcmp(argv[3], "stereo")) {
                    flags |= SMBF_WRITE_STREAM;
                    flags |= SMBF_STEREO;
                } else if (0 != strcmp(argv[3], "mono")) {
                    switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_ERROR,
                                      "invalid mix type: %s, must be mono, mixed, or stereo\n", argv[3]);
                    switch_core_session_rwunlock(lsession);
                    goto done;
                }
                if (argc > 4 && !parse_audio_sample_rate(argv[4], &sampling)) {
                    switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_ERROR,
                                      "invalid sample rate: %s; expected 8-64 kHz in 8 kHz steps\n", argv[4]);
                } else if (!validate_ws_uri(argv[2], &wsUri[0])) {
                    switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_ERROR,
                                      "invalid websocket uri: %s\n", argv[2]);
                } else {
                    status = start_capture(lsession, flags, wsUri, sampling, metadata);
                }
            } else {
                switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_ERROR,
                                  "unsupported mod_audio_stream cmd: %s\n", argv[1]);
            }
            switch_core_session_rwunlock(lsession);
        } else {
            switch_log_printf(SWITCH_CHANNEL_SESSION_LOG(session), SWITCH_LOG_ERROR, "Error locating session %s\n",
                              argv[0]);
        }
    }

    if (status == SWITCH_STATUS_SUCCESS) {
        stream->write_function(stream, "+OK Success\n");
    } else {
        stream->write_function(stream, "-ERR Operation Failed\n");
    }

done:
    switch_safe_free(mycmd);
    return SWITCH_STATUS_SUCCESS;
}

SWITCH_MODULE_LOAD_FUNCTION(mod_audio_stream_load)
{
    switch_api_interface_t *api_interface;

    switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_NOTICE, "mod_audio_stream API loading..\n");

    /* connect my internal structure to the blank pointer passed to me */
    *module_interface = switch_loadable_module_create_module_interface(pool, modname);

    if (switch_mutex_init(&stream_context_mutex, SWITCH_MUTEX_NESTED, pool) != SWITCH_STATUS_SUCCESS) {
        switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_ERROR,
                          "Could not initialize mod_audio_stream context mutex.\n");
        return SWITCH_STATUS_TERM;
    }

    /* create/register custom event message types */
    if (switch_event_reserve_subclass(EVENT_JSON) != SWITCH_STATUS_SUCCESS ||
        switch_event_reserve_subclass(EVENT_CONNECT) != SWITCH_STATUS_SUCCESS ||
        switch_event_reserve_subclass(EVENT_ERROR) != SWITCH_STATUS_SUCCESS ||
        switch_event_reserve_subclass(EVENT_DISCONNECT) != SWITCH_STATUS_SUCCESS) {
        switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_ERROR, "Couldn't register an event subclass for mod_audio_stream API.\n");
        return SWITCH_STATUS_TERM;
    }
    SWITCH_ADD_API(api_interface, "uuid_audio_stream", "audio_stream API", stream_function, STREAM_API_SYNTAX);
    switch_console_set_complete("add uuid_audio_stream ::console::list_uuid start wss-url metadata");
    switch_console_set_complete("add uuid_audio_stream ::console::list_uuid start wss-url");
    switch_console_set_complete("add uuid_audio_stream ::console::list_uuid stop");
    switch_console_set_complete("add uuid_audio_stream ::console::list_uuid pause");
    switch_console_set_complete("add uuid_audio_stream ::console::list_uuid resume");
    switch_console_set_complete("add uuid_audio_stream ::console::list_uuid send_text");
    switch_console_set_complete("add uuid_audio_stream ::console::list_uuid stats");

    switch_log_printf(SWITCH_CHANNEL_LOG, SWITCH_LOG_NOTICE, "mod_audio_stream API successfully loaded\n");

    /* indicate that the module should continue to be loaded */
    return SWITCH_STATUS_SUCCESS;
}

/*
  Called when the system shuts down
  Macro expands to: switch_status_t mod_audio_stream_shutdown() */
SWITCH_MODULE_SHUTDOWN_FUNCTION(mod_audio_stream_shutdown)
{
    switch_event_free_subclass(EVENT_JSON);
    switch_event_free_subclass(EVENT_CONNECT);
    switch_event_free_subclass(EVENT_DISCONNECT);
    switch_event_free_subclass(EVENT_ERROR);

    return SWITCH_STATUS_SUCCESS;
}
