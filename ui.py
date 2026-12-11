"""Local, bilingual browser workspace for the installed meeting transcriber."""
from __future__ import annotations

import argparse
import html
import json
import math
import os
import shutil
import subprocess
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'
os.environ['GRADIO_TEMP_DIR'] = str(ROOT / 'runtime' / 'ui-cache')
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
from local_runtime import configure
configure()

import gradio as gr
from ui_i18n import language_choices, tr

PAGE_SIZE = 50


class FormError(ValueError):
    pass


def time_text(seconds):
    value = max(0, round(float(seconds or 0) * 1000))
    hours, value = divmod(value, 3_600_000)
    minutes, value = divmod(value, 60_000)
    secs, millis = divmod(value, 1000)
    return f'{hours:02}:{minutes:02}:{secs:02}.{millis:03}'


def parse_time(value):
    text = str(value).strip()
    try:
        parts = text.split(':')
        if len(parts) == 3:
            hours, minutes, seconds = int(parts[0]), int(parts[1]), float(parts[2])
            if hours < 0 or not 0 <= minutes < 60 or not 0 <= seconds < 60:
                raise ValueError
            result = hours * 3600 + minutes * 60 + seconds
        elif len(parts) == 1:
            result = float(text)
        else:
            raise ValueError
        if not math.isfinite(result) or result < 0:
            raise ValueError
        return round(result, 3)
    except (ValueError, TypeError):
        raise FormError('invalid_time') from None


def initial_session():
    return {'locale': 'en', 'project_id': None, 'project': None, 'segments': [],
            'speaker_names': {}, 'selected_id': None, 'page': 0, 'dirty': False,
            'row_dirty': False, 'last_job_state': None}


def make_options(language, context, separate_speakers, speaker_mode, speakers):
    count = None
    if separate_speakers and speaker_mode == 'fixed':
        try:
            number = float(speakers)
        except (TypeError, ValueError):
            raise FormError('invalid_speaker_count') from None
        if not math.isfinite(number) or number < 1 or number != int(number):
            raise FormError('invalid_speaker_count')
        count = int(number)
    return {'language': language or 'auto', 'context': context or '',
            'separate_speakers': bool(separate_speakers), 'speakers': count}


def build_app(store=None, manager=None, presets=None):
    """Build without starting a server or importing any speech model."""
    if store is None or presets is None:
        from project_store import ProjectStore, PresetStore
        store = store if store is not None else ProjectStore()
        presets = presets if presets is not None else PresetStore()
    if manager is None:
        from jobs import JobManager
        manager = JobManager(store)

    def project_choices():
        return [(p.get('name') or p.get('source_name') or p['id'], p['id']) for p in store.list_projects()]

    def preset_choices():
        return [(p['name'], p['id']) for p in presets.list_presets()]

    def active():
        return manager.active_project_id()

    def localized(key, session, **kwargs):
        return tr(key, session.get('locale', 'en'), **kwargs)

    def speaker_choices(session):
        ids = list(dict.fromkeys(str(row.get('speaker', 'Unlabeled')) for row in session['segments']))
        return [(session['speaker_names'].get(key, key), key) for key in ids]

    def selected_row(session):
        return next((row for row in session['segments'] if str(row['id']) == str(session['selected_id'])), None)

    def original_recognition(session):
        """Show immutable recognition, including recoverable text after an alignment failure."""
        if not session.get('project_id'):
            return ''
        directory = store.project_dir(session['project_id'])
        for path in [directory / 'original' / 'transcript.txt', directory / 'recognized.txt']:
            if path.is_file():
                return path.read_text(encoding='utf-8-sig')
        return ''

    def load_project(session, project_id):
        project = store.load(project_id)
        session.update(project_id=project_id, project=project,
                       segments=[dict(row) for row in (project.get('result') or {}).get('segments', [])],
                       speaker_names=dict(project.get('speaker_names') or {}), page=0,
                       selected_id=None, dirty=False, row_dirty=False)
        if session['segments']:
            session['selected_id'] = str(session['segments'][0]['id'])
        return session

    def has_row_changes(session, start, end, speaker, text):
        row = selected_row(session)
        if row is None:
            return False
        try:
            return (parse_time(start) != round(float(row['start']), 3)
                    or parse_time(end) != round(float(row['end']), 3)
                    or str(speaker) != str(row.get('speaker', 'Unlabeled'))
                    or (text or '') != row.get('text', ''))
        except FormError:
            return True

    def flush_row(session, start, end, speaker, text):
        row = selected_row(session)
        if row is None:
            return session
        beginning, ending = parse_time(start), parse_time(end)
        duration = (session.get('project') or {}).get('duration_seconds')
        if beginning >= ending or (duration is not None and ending > float(duration) + .000001):
            raise FormError('invalid_time')
        values = {'start': beginning, 'end': ending, 'speaker': str(speaker or row['speaker']), 'text': text}
        if any(row.get(key) != value for key, value in values.items()):
            row.update(values)
            session['dirty'] = True
        if ending-beginning > 180.000001:
            raise FormError('section_too_long')
        index=session['segments'].index(row)
        if ((index and beginning < session['segments'][index-1]['end']-.000001)
                or (index+1<len(session['segments']) and ending > session['segments'][index+1]['start']+.000001)):
            raise FormError('interval_overlap')
        session['row_dirty'] = False
        return session

    def flush_aliases(session, value):
        if value is None:
            return
        names = {str(row[0]): str(row[1]).strip() or str(row[0]) for row in value if len(row) >= 2}
        if names != session['speaker_names']:
            session['speaker_names'] = names
            session['dirty'] = True

    def require_idle():
        if active():
            raise FormError('busy')

    with gr.Blocks(analytics_enabled=False, title='Meeting Transcriber', fill_width=True) as app:
        session = gr.State(initial_session())
        header = gr.HTML(f'<div id="qm-header"><h1>{tr("title")}</h1><p>{tr("subtitle")}</p></div>')
        with gr.Row():
            local = gr.HTML(f'<div id="qm-local">{tr("local")}</div>', scale=4)
            locale = gr.Dropdown([('English', 'en'), ('繁體中文', 'zh-Hant')], value='en', label='Interface / 介面', scale=1, min_width=160)
            theme_mode = gr.Dropdown([(tr(k), k) for k in ['system', 'light', 'dark']], value='system', label=tr('appearance'), scale=1, min_width=160)
        alert = gr.HTML('', elem_id='qm-alert')
        with gr.Row(elem_id='qm-workspace'):
            with gr.Column(scale=1, min_width=230, elem_id='qm-sidebar'):
                navigation = gr.Radio([(tr('new'), 'new'), (tr('projects'), 'projects')], value='new', label=tr('navigation'))
                project_picker = gr.Dropdown(project_choices(), value=None, label=tr('choose_project'), filterable=True)
                with gr.Row(elem_classes='qm-compact'):
                    open_project = gr.Button(tr('open'), size='sm')
                    refresh_projects = gr.Button(tr('refresh'), size='sm')
                discard = gr.Checkbox(False, label=tr('discard'))
                status = gr.HTML(f'<div role="status" aria-live="polite">{tr("ready")}</div>', elem_id='qm-status')
                stop = gr.Button(tr('stop'), variant='stop', interactive=False)
                with gr.Accordion(tr('diagnostics'), open=False) as diagnostics_group:
                    diagnostics = gr.Textbox(label=tr('diagnostics'), lines=8, max_lines=12, interactive=False)

            with gr.Column(scale=4, min_width=340, elem_id='qm-main'):
                with gr.Column(visible=True, min_width=0, elem_classes='qm-card') as new_panel:
                    new_heading = gr.Markdown('## ' + tr('new'))
                    source = gr.UploadButton(file_count='single', type='filepath', file_types=['.wav', '.mp3', '.m4a', '.mp4', '.mkv', '.flac', '.ogg', '.wma', '.aac', '.mov'], label=tr('choose_recording'), size='lg')
                    recording_hint = gr.Markdown(tr('recording_hint'), elem_classes='qm-note')
                    file_info = gr.Markdown(tr('file_info'), elem_classes='qm-note')
                    source_player = gr.Audio(label=tr('playback'), interactive=False, editable=False, autoplay=False, buttons=[],elem_id='qm-source-audio')
                    settings_heading = gr.Markdown('### ' + tr('settings'))
                    language = gr.Dropdown(language_choices(), value='auto', label=tr('language'), info=tr('language_hint'))
                    with gr.Row():
                        separate = gr.Checkbox(True, label=tr('speaker_labels'), scale=1)
                        speaker_mode = gr.Dropdown([(tr('auto'), 'auto'), (tr('fixed'), 'fixed')], value='auto', label=tr('speaker_mode'), scale=1)
                        speaker_count = gr.Number(2, precision=0, minimum=1, label=tr('speaker_count'), interactive=False, scale=1)
                    context = gr.Textbox(label=tr('context'), info=tr('context_hint'), placeholder=tr('context_example'), lines=6, max_lines=12, elem_id='qm-context')
                    with gr.Accordion(tr('presets'), open=False) as presets_group:
                        preset_picker = gr.Dropdown(preset_choices(), value=None, label=tr('preset'))
                        load_preset = gr.Button(tr('load_preset'), size='sm')
                        preset_name = gr.Textbox(label=tr('preset_name'))
                        with gr.Row():
                            save_preset = gr.Button(tr('save_preset'))
                            rename_preset = gr.Button(tr('rename'))
                            delete_preset = gr.Button(tr('delete'))
                        confirm_preset = gr.Checkbox(False, label=tr('confirm_preset_delete'))
                    start = gr.Button(tr('start'), variant='primary', size='lg')

                with gr.Column(visible=False, min_width=0, elem_classes='qm-card') as project_panel:
                    project_title = gr.Markdown('## ' + tr('projects'))
                    with gr.Row():
                        project_name = gr.Textbox(label=tr('project_name'), scale=3)
                        rename_project = gr.Button(tr('rename'), scale=1)
                    review_player = gr.Audio(label=tr('playback'), interactive=False, editable=False, autoplay=False, buttons=[],elem_id='qm-review-audio')
                    dirty_status = gr.HTML('', elem_id='qm-dirty')
                    alignment_status = gr.Markdown('', elem_classes='qm-note')
                    segment_help = gr.Markdown(tr('segment_help'), elem_classes='qm-note')
                    table = gr.Dataframe(headers=[tr(k) for k in ['segment_id', 'start_time', 'end_time', 'speaker', 'text']], value=[], datatype=['str'] * 5, type='array', interactive=False, wrap=True, column_count=5, max_height=520, column_widths=['12%', '14%', '14%', '15%', '45%'], buttons=[], elem_id='qm-segments')
                    with gr.Row():
                        previous = gr.Button(tr('previous'), scale=1)
                        page_info = gr.Markdown('', elem_classes='qm-note')
                        next_page = gr.Button(tr('next'), scale=1)
                    with gr.Group() as detail_panel:
                        selected_id = gr.Textbox(label=tr('selected'), interactive=False)
                        with gr.Row():
                            row_start = gr.Textbox(label=tr('start_time'), info=tr('time_hint'))
                            row_end = gr.Textbox(label=tr('end_time'), info=tr('time_hint'))
                            row_speaker = gr.Dropdown([], value=None, label=tr('speaker'))
                        row_text = gr.Textbox(label=tr('text'), lines=4, max_lines=10, elem_id='qm-editor-text')
                        with gr.Row():
                            apply_row = gr.Button(tr('apply_row'))
                            jump = gr.Button(tr('jump'))
                            preview = gr.Button(tr('preview'))
                        preview_player = gr.Audio(label=tr('preview_audio'), interactive=False, editable=False, autoplay=False, buttons=[],elem_id='qm-preview-audio')
                    with gr.Accordion(tr('aliases'), open=False) as aliases_group:
                        aliases = gr.Dataframe(headers=[tr('speaker_id'), tr('display_name')], value=[], datatype=['str', 'str'], type='array', interactive=True, static_columns=[0], column_count=2, wrap=True, buttons=[])
                    with gr.Row():
                        save = gr.Button(tr('save_edits'), variant='primary')
                        realign = gr.Button(tr('realign'))
                    with gr.Accordion(tr('raw'), open=False) as raw_group:
                        raw_text = gr.Textbox(label=tr('raw'), interactive=False, lines=8, max_lines=15, buttons=['copy'])
                    downloads_heading = gr.Markdown('### ' + tr('downloads'))
                    download_hint = gr.Markdown(tr('download_hint'), elem_classes='qm-note')
                    downloads = gr.File(file_count='multiple', label=tr('downloads'), interactive=False)
                    with gr.Accordion(tr('delete'), open=False) as delete_group:
                        confirm_project = gr.Checkbox(False, label=tr('confirm_project_delete'))
                        delete_project = gr.Button(tr('delete'), variant='stop')
        timer = gr.Timer(1.0, active=True)

        dynamic = [session, header, local, alert, navigation, project_picker, open_project, refresh_projects,
                   discard, status, stop, diagnostics_group, diagnostics, new_panel, project_panel,
                   new_heading, source, recording_hint, file_info, source_player, settings_heading,
                   language, separate, speaker_mode, speaker_count, context, presets_group, preset_picker,
                   load_preset, preset_name, save_preset, rename_preset, delete_preset, confirm_preset,
                   start, project_title, project_name, rename_project, review_player, dirty_status,
                   alignment_status, segment_help, table, previous, page_info, next_page, detail_panel,
                   selected_id, row_start, row_end, row_speaker, row_text, apply_row, jump, preview,
                   preview_player, aliases_group, aliases, save, realign, raw_group, raw_text,
                   downloads_heading, download_hint, downloads, delete_group, confirm_project,
                   delete_project, theme_mode]
        fields = [session, row_start, row_end, row_speaker, row_text]
        setting_fields = [language, context, separate, speaker_mode, speaker_count]

        def message(s, key=None, error=None):
            if error is not None:
                key = str(error) if isinstance(error, FormError) else 'error_generic'
                title = localized('error_title', s)
                detail = localized(key, s)
                extra = '' if isinstance(error, FormError) else '<br><small>' + html.escape(str(error)) + '</small>'
                return {session: s, alert: f'<div class="qm-alert error" role="alert" tabindex="-1"><strong>{html.escape(title)}</strong>{html.escape(detail)}{extra}</div>'}
            return {session: s, alert: '' if not key else f'<div class="qm-alert" role="status">{html.escape(localized(key, s))}</div>'}

        def dirty_html(s):
            key = 'row_dirty' if s['row_dirty'] else ('dirty' if s['dirty'] else 'clean')
            flag = 'true' if s['dirty'] or s['row_dirty'] else 'false'
            return f'<span data-unsaved="{flag}">{html.escape(localized(key, s))}</span>'

        def view(s, include_detail=True):
            project = s.get('project') or {}
            rows = s['segments']
            pages = max(1, (len(rows) + PAGE_SIZE - 1) // PAGE_SIZE)
            s['page'] = max(0, min(s['page'], pages - 1))
            page_rows = rows[s['page'] * PAGE_SIZE:(s['page'] + 1) * PAGE_SIZE]
            data = [[str(row['id']), time_text(row['start']), time_text(row['end']),
                     s['speaker_names'].get(str(row['speaker']), row['speaker']), row['text']] for row in page_rows]
            busy = bool(active())
            changes = project.get('needs_realign') or []
            headers=[localized(k,s) for k in ['segment_id','start_time','end_time','speaker','text']]
            out = {session: s, table: gr.update(value={'headers':headers,'data':data},headers=headers),
                   page_info: localized('page', s, page=s['page'] + 1, pages=pages, count=len(rows)),
                   previous: gr.update(interactive=s['page'] > 0 and not busy),
                   next_page: gr.update(interactive=s['page'] < pages - 1 and not busy),
                   dirty_status: dirty_html(s),
                   alignment_status: localized('needs_realign' if changes else 'aligned', s) if rows else '',
                   project_title: '## ' + html.escape(project.get('name') or localized('empty_project', s)),
                   project_name: gr.update(value=project.get('name', ''), interactive=bool(project) and not busy),
                   raw_text: original_recognition(s),
                   aliases: gr.update(value={'headers':[localized('speaker_id',s),localized('display_name',s)],'data':[[value, s['speaker_names'].get(value, value)] for _, value in speaker_choices(s)]}, interactive=bool(rows) and not busy),
                   start: gr.update(interactive=not busy), stop: gr.update(interactive=busy),
                   save: gr.update(interactive=bool(rows) and not busy), realign: gr.update(interactive=bool(rows) and not busy),
                   rename_project: gr.update(interactive=bool(project) and not busy),
                   delete_project: gr.update(interactive=bool(project) and not busy),
                   apply_row: gr.update(interactive=bool(rows) and not busy),
                   jump: gr.update(interactive=bool(rows) and not busy), preview: gr.update(interactive=bool(rows) and not busy)}
            if include_detail:
                row = selected_row(s)
                out.update({selected_id: str(row['id']) if row else '',
                            row_start: gr.update(value=time_text(row['start']) if row else '', interactive=bool(row) and not busy),
                            row_end: gr.update(value=time_text(row['end']) if row else '', interactive=bool(row) and not busy),
                            row_speaker: gr.update(choices=speaker_choices(s), value=str(row['speaker']) if row else None, interactive=bool(row) and not busy),
                            row_text: gr.update(value=row['text'] if row else '', interactive=bool(row) and not busy)})
            review = project.get('review_path')
            out[review_player] = str(review) if review and Path(review).is_file() else None
            if project.get('result'):
                paths = store.export_paths(project['id'])
                out[downloads] = [str(paths[key]) for key in ['transcript', 'speakers', 'subtitles', 'json'] if key in paths and Path(paths[key]).is_file()]
            else:
                out[downloads] = None
            return out

        def translate(s, code):
            s['locale'] = code
            labels = {theme_mode:'appearance', navigation:'navigation', project_picker:'choose_project', discard:'discard',
                      diagnostics:'diagnostics', source:'choose_recording', source_player:'playback', language:'language',
                      separate:'speaker_labels', speaker_mode:'speaker_mode', speaker_count:'speaker_count', context:'context',
                      preset_picker:'preset', preset_name:'preset_name', confirm_preset:'confirm_preset_delete',
                      project_name:'project_name', review_player:'playback', selected_id:'selected', row_start:'start_time',
                      row_end:'end_time', row_speaker:'speaker', row_text:'text', preview_player:'preview_audio',
                      raw_text:'raw', downloads:'downloads', confirm_project:'confirm_project_delete'}
            out = {component: gr.update(label=localized(key,s)) for component,key in labels.items()}
            buttons = {open_project:'open', refresh_projects:'refresh', stop:'stop', load_preset:'load_preset', save_preset:'save_preset',
                       rename_preset:'rename', delete_preset:'delete', start:'start', rename_project:'rename', previous:'previous',
                       next_page:'next', apply_row:'apply_row', jump:'jump', preview:'preview', save:'save_edits', realign:'realign', delete_project:'delete'}
            out.update({component: gr.update(value=localized(key,s)) for component,key in buttons.items()})
            out.update({session:s, header:f'<div id="qm-header"><h1>{localized("title",s)}</h1><p>{localized("subtitle",s)}</p></div>',
                        local:f'<div id="qm-local">{localized("local",s)}</div>',
                        navigation:gr.update(label=localized('navigation',s),choices=[(localized('new',s),'new'),(localized('projects',s),'projects')]),
                        theme_mode:gr.update(label=localized('appearance',s),choices=[(localized(k,s),k) for k in ['system','light','dark']]),
                        language:gr.update(label=localized('language',s),info=localized('language_hint',s),choices=language_choices(code)),
                        speaker_mode:gr.update(label=localized('speaker_mode',s),choices=[(localized('auto',s),'auto'),(localized('fixed',s),'fixed')]),
                        context:gr.update(label=localized('context',s),info=localized('context_hint',s),placeholder=localized('context_example',s)),
                        row_start:gr.update(label=localized('start_time',s),info=localized('time_hint',s)),
                        row_end:gr.update(label=localized('end_time',s),info=localized('time_hint',s)),
                        table:gr.update(headers=[localized(k,s) for k in ['segment_id','start_time','end_time','speaker','text']]),
                        aliases:gr.update(headers=[localized('speaker_id',s),localized('display_name',s)]),
                        dirty_status:dirty_html(s), new_heading:'## '+localized('new',s), settings_heading:'### '+localized('settings',s),
                        recording_hint:localized('recording_hint',s), segment_help:localized('segment_help',s),
                        downloads_heading:'### '+localized('downloads',s), download_hint:localized('download_hint',s),
                        presets_group:gr.update(label=localized('presets',s)), aliases_group:gr.update(label=localized('aliases',s)),
                        raw_group:gr.update(label=localized('raw',s)),delete_group:gr.update(label=localized('delete',s)),
                        diagnostics_group:gr.update(label=localized('diagnostics',s))})
            if (s.get('project') or {}).get('result'):
                out[alignment_status] = localized('needs_realign' if s['project'].get('needs_realign') else 'aligned',s)
            # Gradio keeps column names inside the dataframe value as well as
            # its headers property. Update both without touching row-editor drafts.
            localized_view=view(s,include_detail=False)
            for component in [table,page_info,aliases]:
                out[component]=localized_view[component]
            if not s.get('source_info'):
                out[file_info]=localized('file_info',s)
            return out

        def navigate(s, begin, ending, speaker, text, destination, allow_discard):
            try:
                changed = s['dirty'] or s['row_dirty'] or has_row_changes(s,begin,ending,speaker,text)
                if changed and not allow_discard:
                    raise FormError('unsaved_guard')
                if changed and allow_discard and s['project_id']:
                    load_project(s,s['project_id'])
                out = view(s)
                out.update({new_panel:gr.update(visible=destination=='new'),project_panel:gr.update(visible=destination=='projects'),discard:False})
                out.update(message(s))
                return out
            except Exception as error:
                out = message(s,error=error)
                out[navigation] = gr.update(value='projects' if s['project_id'] else 'new')
                return out

        def open_selected(s,begin,ending,speaker,text,project_id,allow_discard):
            try:
                if not project_id: raise FormError('need_project')
                changed=s['dirty'] or s['row_dirty'] or has_row_changes(s,begin,ending,speaker,text)
                if changed and not allow_discard: raise FormError('unsaved_guard')
                load_project(s,project_id)
                out=view(s)
                out.update({navigation:gr.update(value='projects'),new_panel:gr.update(visible=False),project_panel:gr.update(visible=True),discard:False})
                out.update(message(s))
                return out
            except Exception as error: return message(s,error=error)

        def input_changed(s):
            if selected_row(s): s['row_dirty']=True
            return {session:s,dirty_status:dirty_html(s)}

        def aliases_changed(s, values):
            try:
                require_idle(); flush_aliases(s,values)
                return {session:s,dirty_status:dirty_html(s)}
            except Exception as error:return message(s,error=error)

        def apply_current(s,begin,ending,speaker,text):
            try:
                require_idle(); flush_row(s,begin,ending,speaker,text)
                out=view(s);out.update(message(s));return out
            except Exception as error:return message(s,error=error)

        def select_segment(s,begin,ending,speaker,text,event:gr.SelectData):
            try:
                require_idle();flush_row(s,begin,ending,speaker,text)
                if event.row_value: s['selected_id']=str(event.row_value[0])
                out=view(s);out.update(message(s));return out
            except Exception as error:return message(s,error=error)

        def move_page(s,begin,ending,speaker,text,direction):
            try:
                require_idle();flush_row(s,begin,ending,speaker,text)
                s['page'] += direction
                first=max(0,s['page'])*PAGE_SIZE
                if first<len(s['segments']):s['selected_id']=str(s['segments'][first]['id'])
                out=view(s);out.update(message(s));return out
            except Exception as error:return message(s,error=error)

        def save_current(s,begin,ending,speaker,text,alias_rows):
            require_idle()
            if not s['project_id']:raise FormError('need_project')
            flush_row(s,begin,ending,speaker,text);flush_aliases(s,alias_rows)
            if s['dirty']:
                chosen=s['selected_id'];page=s['page']
                project=store.save_edits(s['project_id'],s['project']['revision'],s['segments'],s['speaker_names'])
                load_project(s,project['id']);s['selected_id']=chosen;s['page']=page
            return s

        def save_clicked(s,begin,ending,speaker,text,alias_rows):
            try:
                save_current(s,begin,ending,speaker,text,alias_rows)
                out=view(s);out.update(message(s,'saved'));return out
            except Exception as error:return message(s,error=error)

        def realign_clicked(s,begin,ending,speaker,text,alias_rows):
            try:
                save_current(s,begin,ending,speaker,text,alias_rows)
                if not s['project'].get('needs_realign'):raise FormError('no_changes_realign')
                manager.start_realignment(s['project_id'],s['project']['revision'])
                s['last_job_state']='running'
                out=view(s);out.update(message(s));return out
            except Exception as error:return message(s,error=error)

        def jump_clicked(s,begin):
            try:
                if not s['selected_id']:raise FormError('need_segment')
                position=parse_time(begin)
                return {review_player:gr.update(playback_position=position),alert:''}
            except Exception as error:return message(s,error=error)

        def preview_clicked(s,begin,ending):
            try:
                if not s['project_id']:raise FormError('need_project')
                clip=store.preview(s['project_id'],parse_time(begin),parse_time(ending))
                return {preview_player:str(clip),alert:''}
            except Exception as error:return message(s,error=error)

        def start_clicked(s,file,lang,prompt,split,mode,count):
            try:
                require_idle()
                if not file:raise FormError('need_file')
                if s['dirty'] or s['row_dirty']:raise FormError('unsaved_guard')
                options=make_options(lang,prompt,split,mode,count)
                project_id=manager.start_transcription(str(file),options)
                load_project(s,project_id);s['last_job_state']='running'
                out=view(s)
                out.update({project_picker:gr.update(choices=project_choices(),value=project_id),navigation:gr.update(value='projects'),new_panel:gr.update(visible=False),project_panel:gr.update(visible=True)})
                out.update(message(s));return out
            except Exception as error:return message(s,error=error)

        def stop_clicked(s):
            try:
                job_id=active()
                if job_id:manager.stop(job_id)
                return message(s)
            except Exception as error:return message(s,error=error)

        def poll(s, split=True, mode='auto'):
            job_id=active()
            target=job_id or s.get('project_id')
            if not target:return {status:f'<div role="status">{localized("ready",s)}</div>',start:gr.update(interactive=True),stop:gr.update(interactive=False)}
            try:snapshot=manager.snapshot(target) or {}
            except Exception:return {}
            state=snapshot.get('state','')
            stage=snapshot.get('stage') or state or 'ready'
            busy=bool(job_id)
            caption=localized(stage if stage in ['preparing','decoding','diarization','loading_models','transcribing','aligning','saving','waiting_gpu'] else state or 'ready',s)
            current,total=snapshot.get('current'),snapshot.get('total')
            if current is not None and total:caption+=' · '+localized('part',s,current=current,total=total)
            indicator='<span class="qm-spinner" aria-hidden="true"></span>' if busy else ''
            out={status:f'<div role="status" aria-live="polite">{indicator}{html.escape(caption)}</div>',stop:gr.update(interactive=busy),start:gr.update(interactive=not busy)}
            for component in [source, language, separate, context, preset_picker, preset_name,
                              load_preset, save_preset, rename_preset, delete_preset, confirm_preset]:
                out[component]=gr.update(interactive=not busy)
            out[speaker_mode]=gr.update(interactive=bool(split) and not busy)
            out[speaker_count]=gr.update(interactive=bool(split) and mode=='fixed' and not busy)
            # A job may have started from another tab: lock controls without
            # replacing their values, so an unsaved selected-row draft survives.
            has_rows=bool(s['segments'])
            for component in [row_start,row_end,row_speaker,row_text,aliases,apply_row,jump,preview,save,realign]:
                out[component]=gr.update(interactive=has_rows and not busy)
            out[rename_project]=gr.update(interactive=bool(s['project_id']) and not busy)
            out[delete_project]=gr.update(interactive=bool(s['project_id']) and not busy)
            out[project_name]=gr.update(interactive=bool(s['project_id']) and not busy)
            logs=snapshot.get('log_tail') or ''
            out[diagnostics]='\n'.join(str(item) for item in logs) if isinstance(logs,list) else str(logs)
            if job_id and not s.get('project_id'):
                load_project(s,job_id);out.update(view(s))
            if state in ['completed','cancelled','failed','interrupted'] and state!=s.get('last_job_state'):
                s['last_job_state']=state
                if s.get('project_id')==target and not s['dirty'] and not s['row_dirty']:
                    selected=s['selected_id'];page=s['page'];load_project(s,target);s['last_job_state']=state
                    if any(str(row['id'])==str(selected) for row in s['segments']):s['selected_id']=selected
                    s['page']=page;out.update(view(s))
                out[project_picker]=gr.update(choices=project_choices())
                if snapshot.get('error'):out.update(message(s,error=RuntimeError(str(snapshot['error']))))
            return out

        def initialize(s):
            out=translate(s,'en')
            running=active()
            if running:
                load_project(s,running);s['last_job_state']='running';out.update(view(s))
                out.update({project_picker:gr.update(choices=project_choices(),value=running),
                            navigation:gr.update(value='projects'),new_panel:gr.update(visible=False),project_panel:gr.update(visible=True)})
            out.update(poll(s));return out

        def file_changed(s,path):
            if not path:return {source_player:None,file_info:localized('file_info',s)}
            try:
                probe=shutil.which('ffprobe')
                duration=''
                if probe:
                    result=subprocess.run([probe,'-v','error','-show_entries','format=duration','-of','json',str(path)],capture_output=True,text=True,timeout=25,check=True)
                    seconds=float(json.loads(result.stdout)['format']['duration'])
                    duration=time_text(seconds)
                s['source_info']=html.escape(Path(path).name)+' · '+duration
                return {session:s,source_player:str(path),file_info:s['source_info'],alert:''}
            except Exception as error:return message(s,error=error)

        def preset_action(s,preset_id,name,confirm,lang,prompt,split,mode,count,action):
            try:
                require_idle()
                if action=='load':
                    item=next((p for p in presets.list_presets() if p['id']==preset_id),None)
                    if not item:raise FormError('need_preset')
                    options=item['options'];number=options.get('speakers')
                    return {language:gr.update(value=options.get('language','auto')),context:gr.update(value=options.get('context','')),
                            separate:gr.update(value=options.get('separate_speakers',True)),speaker_mode:gr.update(value='fixed' if number else 'auto'),
                            speaker_count:gr.update(value=number or 2,interactive=bool(number)),preset_name:gr.update(value=item['name']),alert:''}
                if action=='save':
                    if not name.strip():raise FormError('need_name')
                    item=presets.save(name,make_options(lang,prompt,split,mode,count),preset_id=preset_id)
                    chosen=item['id'] if isinstance(item,dict) else preset_id
                elif action=='rename':
                    if not preset_id:raise FormError('need_preset')
                    if not name.strip():raise FormError('need_name')
                    presets.rename(preset_id,name);chosen=preset_id
                else:
                    if not preset_id:raise FormError('need_preset')
                    if not confirm:raise FormError('need_confirm')
                    presets.delete(preset_id);chosen=None
                out=message(s,'deleted' if action=='delete' else 'preset_saved')
                out.update({preset_picker:gr.update(choices=preset_choices(),value=chosen),confirm_preset:False})
                if action=='delete':out[preset_name]=''
                return out
            except Exception as error:return message(s,error=error)

        def project_action(s,name,confirm,action):
            try:
                require_idle()
                if not s['project_id']:raise FormError('need_project')
                if action=='delete':
                    if not confirm:raise FormError('need_confirm')
                    store.delete(s['project_id']);code=s['locale'];s.clear();s.update(initial_session());s['locale']=code
                    out=view(s)
                else:
                    if not name.strip():raise FormError('need_name')
                    store.rename(s['project_id'],name)
                    # Do not discard an unsaved text/timing draft when only renaming.
                    s['project']['name']=name
                    out={project_title:'## '+html.escape(name),project_name:gr.update(value=name)}
                out.update(message(s,'deleted' if action=='delete' else 'saved'))
                out.update({project_picker:gr.update(choices=project_choices(),value=s['project_id']),confirm_project:False})
                return out
            except Exception as error:return message(s,error=error)

        def event(component,event_name,fn,inputs):
            return getattr(component,event_name)(fn=fn,inputs=inputs,outputs=dynamic,queue=False,api_visibility='private',show_progress='hidden')

        locale.change(fn=translate,inputs=[session,locale],outputs=dynamic,queue=False,
                      js='(state, code) => { window.QwenUI?.setLocale(code); return [state, code]; }',
                      api_visibility='private',show_progress='hidden')
        theme_mode.change(fn=None,inputs=[theme_mode],outputs=[],queue=False,js='(mode) => { window.QwenUI?.setTheme(mode); return []; }',api_visibility='private')
        event(navigation,'input',navigate,fields+[navigation,discard])
        event(open_project,'click',open_selected,fields+[project_picker,discard])
        event(refresh_projects,'click',lambda s:{project_picker:gr.update(choices=project_choices())},[session])
        event(source,'upload',file_changed,[session,source])
        for control in [row_start,row_end,row_speaker,row_text]:event(control,'input',input_changed,[session])
        event(aliases,'input',aliases_changed,[session,aliases])
        event(apply_row,'click',apply_current,fields)
        event(table,'select',select_segment,fields)
        event(previous,'click',lambda *args:move_page(*args,-1),fields)
        event(next_page,'click',lambda *args:move_page(*args,1),fields)
        event(save,'click',save_clicked,fields+[aliases])
        event(realign,'click',realign_clicked,fields+[aliases])
        event(jump,'click',jump_clicked,[session,row_start])
        event(preview,'click',preview_clicked,[session,row_start,row_end])
        event(start,'click',start_clicked,[session,source]+setting_fields)
        event(stop,'click',stop_clicked,[session])
        event(timer,'tick',poll,[session,separate,speaker_mode])
        for button,action in [(load_preset,'load'),(save_preset,'save'),(rename_preset,'rename'),(delete_preset,'delete')]:
            event(button,'click',lambda *args,_action=action:preset_action(*args,_action),[session,preset_picker,preset_name,confirm_preset]+setting_fields)
        event(rename_project,'click',lambda *args:project_action(*args,'rename'),[session,project_name,confirm_project])
        event(delete_project,'click',lambda *args:project_action(*args,'delete'),[session,project_name,confirm_project])
        def speaker_controls(enabled,mode):
            busy=bool(active())
            return gr.update(interactive=enabled and not busy),gr.update(interactive=enabled and mode=='fixed' and not busy)
        gr.on(triggers=[separate.change,speaker_mode.change],fn=speaker_controls,inputs=[separate,speaker_mode],outputs=[speaker_mode,speaker_count],queue=False,api_visibility='private')
        app.load(initialize,[session],dynamic,queue=False,api_visibility='private').then(
            fn=None,inputs=[],outputs=[theme_mode,locale],
            js='() => [window.QwenUI?.getTheme() || "system", window.QwenUI?.getLocale() || "en"]',
            queue=False,api_visibility='private')

    app._qm_store=store
    app._qm_manager=manager
    app._qm_callbacks={'flush_row':flush_row,'has_row_changes':has_row_changes,'view':view,
                       'save':save_clicked,'realign':realign_clicked,'select':select_segment,'page':move_page,
                       'translate':translate,'open':open_selected,'navigate':navigate,'initialize':initialize,
                       'project_action':project_action,'poll':poll,'start':start_clicked,'preset_action':preset_action}
    return app


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=7860)
    parser.add_argument('--no-browser',action='store_true')
    args=parser.parse_args()
    if not args.no_browser:
        url=f'http://127.0.0.1:{args.port}'
        try:
            with urllib.request.urlopen(url+'/config',timeout=1) as response:
                existing=json.loads(response.read(1_000_000))
            if existing.get('title')=='Meeting Transcriber':
                webbrowser.open(url)
                return
        except (OSError,ValueError):
            pass
    app=build_app()
    cache=ROOT/'runtime'/'ui-cache'
    cache.mkdir(parents=True,exist_ok=True)
    theme=gr.themes.Base(primary_hue='blue',neutral_hue='slate',font=['Segoe UI','Microsoft JhengHei','system-ui','sans-serif'],font_mono=['Consolas','monospace'])
    theme=theme.set(body_text_color='#172033',body_text_color_dark='#edf2fa',
                    body_text_color_subdued='#526176',body_text_color_subdued_dark='#bac6d8',
                    block_label_text_color='#526176',block_label_text_color_dark='#bac6d8',
                    block_info_text_color='#526176',block_info_text_color_dark='#bac6d8',
                    input_placeholder_color='#526176',input_placeholder_color_dark='#bac6d8',
                    button_primary_background_fill='#1d4ed8',button_primary_background_fill_dark='#1d4ed8',
                    button_primary_background_fill_hover='#1e40af',button_primary_background_fill_hover_dark='#1e40af',
                    button_primary_text_color='#ffffff',button_primary_text_color_dark='#ffffff')
    try:
        app.launch(server_name='127.0.0.1',server_port=args.port,inbrowser=not args.no_browser,share=False,
                   theme=theme,css=(ROOT/'ui.css').read_text(encoding='utf-8'),js=(ROOT/'ui.js').read_text(encoding='utf-8'),
                   footer_links=[],show_error=False,enable_monitoring=False,strict_cors=True,
                   allowed_paths=[str(ROOT/'Transcripts'),str(cache)],
                   blocked_paths=[str(ROOT/'models'),str(ROOT/'.venv'),str(ROOT/'runtime'/'huggingface')])
    finally:
        app._qm_manager.shutdown()


if __name__=='__main__':
    main()
