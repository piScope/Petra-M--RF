"""
GUI controls shared by RF port boundaries.
"""
import numpy as np
import wx

from ifigure.utils.edit_list import EditListPanel, Panel
from ifigure.widgets.miniframe_with_windowlist import DialogWithWindowList
from petram.phys.common.rf_portmodes.mode_catalog import is_zero_power


class PortPowerPanel(Panel):
    """
    Edit nominal power beside a read-only real-forward-power field.
    """

    def __init__(self, parent, id, setting):
        super().__init__(parent, id)
        self.forward_power = setting['forward_power']
        self.input = EditListPanel(self, list=setting['elp'],
                                   call_sendevent=self, edge=0)
        self.real_power = wx.TextCtrl(self, value='--',
                                      style=wx.TE_READONLY | wx.BORDER_NONE,
                                      size=(75, -1))
        self.real_power.SetToolTip('Analytically computed real forward power [W]')
        self.real_power.CScheme = 'form'
        
        sizer = wx.BoxSizer(wx.HORIZONTAL)
        sizer.Add(self.input, 1, wx.EXPAND)
        sizer.Add(wx.StaticText(self, label='Real forward [W]'),
                  0, wx.ALIGN_CENTER_VERTICAL | wx.LEFT | wx.RIGHT, 8)
        sizer.Add(self.real_power, 0, wx.ALIGN_CENTER_VERTICAL)
        self.SetSizer(sizer)

    def GetValue(self):
        return [self.input.GetValue()[0], self.real_power.GetValue()]

    def SetValue(self, value):
        self.input.SetValue([value[0]])
        self.real_power.ChangeValue(self.forward_power(self))


class PortForwardPowerSummary(Panel):
    """
    Display per-mode real forward powers in the main multimode panel.
    """

    def __init__(self, parent, id, setting):
        super().__init__(parent, id)
        self.forward_power = setting['forward_power']
        self.text = wx.TextCtrl(self, value='--', style=wx.TE_READONLY | wx.BORDER_NONE)
        self.text.CScheme = 'form'
        layout = wx.BoxSizer(wx.HORIZONTAL)
        layout.Add(self.text, 1, wx.EXPAND)
        self.SetSizer(layout)

    def GetValue(self):
        return self.text.GetValue()

    def SetValue(self, value):
        self.text.ChangeValue(self.forward_power(self))


class PortModeDialog(DialogWithWindowList):
    """
    Stage multimode retention and excitation settings without mutating a model.

    Candidates and an optional candidate_provider(count) are supplied by port
    setup. Geometry analysis, candidate enumeration, and plotting are not
    performed by this dialog. An optional mode_restriction(mode) returns a
    reason the mode cannot be retained or driven, or None if it is eligible.
    GetValue returns accepted settings as plain data.
    """

    RETAIN, MODE, STATE, BETA_REAL, BETA_IMAG, WAVELENGTH, DECAY, POWER, PHASE, REAL_POWER = range(10)
    columns = (('Retain', 55), ('Mode', 110), ('Propagation', 100),
               ('Re(beta)\n[1/m]', 90), ('Im(beta)\n[1/m]', 90),
               ('Normal wavelength\n[m]', 145), ('Decay length\n[m]', 100),
               ('Power', 105), ('Phase\n[deg]', 95), ('Real forward\n[W]', 95))

    def __init__(self, parent, candidates, settings, title='Multimode port settings',
                 candidate_provider=None, diagnostic=None, forward_power=None,
                 *, mode_restriction=None, power_unit='W'):
        import wx.grid as gridlib
        super().__init__(parent, title=title, size=(1100, 460),
                         style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER)
        self.SetMinSize((850, 330))
        self.candidates = list(candidates)
        self.candidate_provider = candidate_provider
        self.diagnostic = diagnostic
        self.forward_power = forward_power
        self.mode_restriction = mode_restriction
        self._requested_count = settings['candidate_count']
        retained = settings['retained'].split()
        self._edits = {}
        for label in retained:
            excitation = settings['excitation'][label]
            self._edits[label] = dict(retain=True, **excitation)

        propagated = self._propagating_count()
        count = settings['candidate_count']
        count = propagated+3 if count is None else count
        count = max(1, count, propagated)
        self.count = wx.SpinCtrl(self, min=max(1, propagated), max=max(100000, count),
                                 initial=count,
                                 style=wx.SP_ARROW_KEYS | wx.TE_PROCESS_ENTER)
        self._displayed_count = self.count.GetValue()
        self.count.Enable(candidate_provider is not None)
        self.count.SetToolTip('Requested total candidates. Complete mode groups and retained modes can add rows.')
        header = wx.BoxSizer(wx.HORIZONTAL)
        header.Add(wx.StaticText(self, label='Number of modes'),
                   0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        header.Add(self.count, 0)

        self.grid = gridlib.Grid(self)
        self.grid.CreateGrid(0, len(self.columns))
        self.grid.SetSelectionMode(gridlib.Grid.SelectRows)
        self.grid.SetRowLabelSize(40)
        self.grid.SetColLabelSize(42)
        self.grid.SetDefaultRowSize(28)
        for column, (label, width) in enumerate(self.columns):
            if label == 'Real forward\n[W]':
                label = f'Real forward\n[{power_unit}]'
            elif label == 'Power' and power_unit != 'W':
                label = f'Power\n[{power_unit}]'
            self.grid.SetColLabelValue(column, label)
            self.grid.SetColSize(column, width)
        self.message = wx.StaticText(self, label='')
        buttons = self.CreateStdDialogButtonSizer(wx.OK | wx.CANCEL)
        layout = wx.BoxSizer(wx.VERTICAL)
        layout.Add(header, 0, wx.ALL, 10)
        layout.Add(self.grid, 1, wx.EXPAND | wx.LEFT | wx.RIGHT, 10)
        layout.Add(self.message, 0, wx.EXPAND | wx.ALL, 10)
        layout.Add(buttons, 0, wx.ALIGN_RIGHT | wx.LEFT | wx.RIGHT | wx.BOTTOM, 10)
        self.SetSizer(layout)
        self._fill_grid()
        self.count.Bind(wx.EVT_SPINCTRL, self.on_count)
        self.count.Bind(wx.EVT_TEXT_ENTER, self.on_count)
        self.grid.Bind(gridlib.EVT_GRID_CELL_CHANGED, self.on_cell_changed)
        self.grid.Bind(gridlib.EVT_GRID_CELL_RIGHT_CLICK, self.on_retain_menu)
        self.grid.Bind(gridlib.EVT_GRID_LABEL_RIGHT_CLICK, self.on_retain_menu)
        self.Bind(wx.EVT_BUTTON, self.on_ok, id=wx.ID_OK)
        self.CentreOnParent()

    def _propagating_count(self):
        return sum(mode.propagating is True and self._restriction(mode) is None
                   for mode in self.candidates)

    def _restriction(self, mode):
        if mode.at_cutoff:
            return 'exact cutoff is unsupported.'
        if self.mode_restriction is not None:
            reason = self.mode_restriction(mode)
            if reason is not None:
                return reason
        if mode.beta is None and self.candidate_provider is not None:
            return 'mode is unavailable for this aperture.'
        return None

    def _fill_grid(self):
        """
        Display supplied propagation data and the current staged edits.
        """
        import wx.grid as gridlib

        rows = self.grid.GetNumberRows()
        if rows:
            self.grid.DeleteRows(0, rows)
        if self.candidates:
            self.grid.AppendRows(len(self.candidates))
        readonly_colour = wx.SystemSettings.GetColour(wx.SYS_COLOUR_BTNFACE)
        unavailable_colour = readonly_colour.ChangeLightness(92)
        for row, mode in enumerate(self.candidates):
            edit = self._edits.setdefault(mode.label,
                                           {'retain': False, 'power': '0', 'phase': '0'})
            restriction = self._restriction(mode)
            if mode.at_cutoff:
                state = 'Cutoff'
            elif restriction is not None:
                state = 'Unavailable'
            elif mode.propagating is None:
                state = '--'
            else:
                state = 'Propagating' if mode.propagating else 'Evanescent'
            values = ['1' if edit['retain'] else '', mode.label, state,
                      self._number(mode.beta.real if mode.beta is not None else None),
                      self._number(mode.beta.imag if mode.beta is not None else None),
                      self._number(mode.wavelength), self._number(mode.decay_length),
                      edit['power'], edit['phase'], self._real_power(mode, edit['power'])]
            for column, value in enumerate(values):
                self.grid.SetCellValue(row, column, value)
                if restriction is not None:
                    editable = ((column == self.RETAIN and edit['retain'])
                                or (column == self.POWER and not is_zero_power(edit['power'])))
                else:
                    editable = column in (self.RETAIN, self.POWER, self.PHASE)
                self.grid.SetReadOnly(row, column, not editable)
                if restriction is not None:
                    self.grid.SetCellBackgroundColour(row, column, unavailable_colour)
                elif not editable:
                    self.grid.SetCellBackgroundColour(row, column, readonly_colour)
            self.grid.SetCellRenderer(row, self.RETAIN, gridlib.GridCellBoolRenderer())
            self.grid.SetCellEditor(row, self.RETAIN, gridlib.GridCellBoolEditor())
        self._status()

    @staticmethod
    def _number(value):
        return '--' if value is None else f'{value:.6g}'

    def _real_power(self, mode, power):
        return '--' if self.forward_power is None else self.forward_power(mode, power)

    def _status(self):
        if self.diagnostic:
            text = self.diagnostic
        elif self.candidate_provider is None and any(mode.beta is None for mode in self.candidates):
            text = 'Propagation data are unavailable until aperture geometry is analyzed.'
        else:
            text = f'{len(self.candidates)} modes shown'
            if self.candidate_provider is not None:
                text += f' ({self.count.GetValue()} requested)'
            text += '. Select Retain to keep an outgoing channel.'
        self.message.SetForegroundColour(wx.SystemSettings.GetColour(wx.SYS_COLOUR_WINDOWTEXT))
        self.message.SetLabel(text)
        self.Layout()

    def _save_edits(self):
        if self.grid.IsCellEditControlEnabled():
            self.grid.SaveEditControlValue()
            self.grid.DisableCellEditControl()
        for row, mode in enumerate(self.candidates):
            self._edits[mode.label] = {
                'retain': self.grid.GetCellValue(row, self.RETAIN) == '1',
                'power': self.grid.GetCellValue(row, self.POWER).strip(),
                'phase': self.grid.GetCellValue(row, self.PHASE).strip()}

    @staticmethod
    def _validate_expression(text, label, real=False):
        import ast
        import math

        if not text:
            raise ValueError(f'{label}: enter an expression.')
        try:
            ast.parse(text, mode='eval')
        except SyntaxError:
            raise ValueError(f'{label}: invalid expression.') from None
        try:
            value = complex(text)
        except ValueError:
            return  # Namespace expressions are evaluated by port setup later.
        if not (math.isfinite(value.real) and math.isfinite(value.imag)):
            raise ValueError(f'{label}: the value must be finite.')
        if real and value.imag != 0:
            raise ValueError(f'{label}: the value must be real.')

    def GetValue(self):
        """
        Return validated settings; power/phase expressions remain unevaluated.
        """
        self._save_edits()
        retained, excitation = [], {}
        for mode in self.candidates:
            edit = self._edits[mode.label]
            if edit['retain'] or not is_zero_power(edit['power']):
                restriction = self._restriction(mode)
                if restriction is not None:
                    raise ValueError(f'{mode.label}: {restriction}')
            if not edit['retain']:
                if not is_zero_power(edit['power']):
                    raise ValueError(f'{mode.label}: select Retain or set power to 0.')
                continue
            self._validate_expression(edit['power'], f'{mode.label} power')
            self._validate_expression(edit['phase'], f'{mode.label} phase', real=True)
            retained.append(mode.label)
            excitation[mode.label] = {'power': edit['power'], 'phase': edit['phase']}
        return {'retained': ' '.join(retained), 'excitation': excitation,
                'candidate_count': self._requested_count}

    def on_ok(self, event):
        if self.candidate_provider is not None and self.count.GetValue() != self._displayed_count:
            if not self.on_count(event):
                return
        try:
            self.GetValue()
        except ValueError as error:
            self.message.SetForegroundColour(wx.RED)
            self.message.SetLabel(str(error))
            self.Layout()
            return
        self.EndModal(wx.ID_OK)

    def on_cell_changed(self, event):
        if event.GetCol() == self.POWER:
            row = event.GetRow()
            power = self.grid.GetCellValue(row, self.POWER)
            self.grid.SetCellValue(row, self.REAL_POWER, self._real_power(self.candidates[row], power))
        self._status()
        event.Skip()

    def on_retain_menu(self, event):
        """
        Open the bulk retention menu from a grid cell or label.
        """
        menu = wx.Menu()
        try:
            actions = (('Select all propagating modes', 'propagating'),
                       ('Select all', 'all'),
                       ('Clear all selections', 'clear'))
            for label, selection in actions:
                item = menu.Append(wx.ID_ANY, label)
                menu.Bind(wx.EVT_MENU, lambda evt, choice=selection: self._select_modes(choice),
                          item)
            self.grid.PopupMenu(menu)
        finally:
            menu.Destroy()

    def _select_modes(self, selection):
        """
        Change the staged Retain checkboxes while preserving excitation entries.
        """
        self._save_edits()
        for mode in self.candidates:
            if selection == 'clear':
                self._edits[mode.label]['retain'] = False
            elif (mode.beta is not None and self._restriction(mode) is None
                  and (selection == 'all' or mode.propagating)):
                self._edits[mode.label]['retain'] = True
        self._fill_grid()

    def on_count(self, event):
        """
        Refresh through an injected catalog while preserving retained entries.
        """
        if self.candidate_provider is None:
            return
        self._save_edits()
        requested = self.count.GetValue()
        try:
            candidates = list(self.candidate_provider(requested))
        except ValueError as error:
            self.message.SetForegroundColour(wx.RED)
            self.message.SetLabel(str(error))
            self.Layout()
            return False
        self._requested_count = requested
        labels = {mode.label for mode in candidates}
        for mode in self.candidates:
            edit = self._edits[mode.label]
            if mode.label not in labels and (edit['retain'] or not is_zero_power(edit['power'])):
                candidates.append(mode)
        self.candidates = candidates
        propagated = self._propagating_count()
        self.count.SetRange(max(1, propagated), max(100000, requested))
        self._displayed_count = self.count.GetValue()
        self._fill_grid()
        return True


def open_incident_viewer():
    """
    Open a WaveViewer owned by the piScope application window.
    """
    from ifigure._private.interactive_wxapp import get_topwindow, newbook
    from ifigure.widgets.wave_viewer import WaveViewer

    book = newbook(basename='port_preview')
    return get_topwindow().open_book_in_newviewer(WaveViewer, book, kwargs={'sign': -1})


def plot_incident_fields(port_idx, fields, *, components, main_viewer=None,
                         viewer=None, individual=False,
                         symmetric_limits=False, power_unit='W'):
    """
    Show the coherent incident E phasor in a WaveViewer.

    Run in the piScope application to copy the wire and view from its main
    model viewer. The optional individual views include each mode's real forward
    power. The source viewer's plot objects are read without changing them.
    """
    vertices, triangles, modes = fields
    wires = []
    if main_viewer is not None:
        from petram.utils import setup_figure

        for name, obj in main_viewer.get_axes().get_children():
            if name.startswith('edge') and not name.endswith('meshed'):
                wires.append((obj.getp('v').copy(), obj.getvar('idxset').copy()))

    if viewer is None:
        viewer = open_incident_viewer()

    patterns = [('Total incident E', np.sum([field for _, field, _ in modes], axis=0))]
    if individual:
        patterns.extend((f'{label} incident E ({power:.6g} {power_unit} forward)', field)
                        for label, field, power in modes)

    count = len(components)
    viewer.nsec(len(patterns), count, sort='row')
    if count == 2:
        component_labels = f'Left: {components[0]}  ·  Right: {components[1]}'
    else:
        component_labels = '  ·  '.join(components)
    quantity = 'incident electric field' if individual else 'total incident electric field'
    heading = f'Port {port_idx} {quantity} [V/m]  |  {component_labels}'
    if individual:
        row_labels = [f'Row {row}: {label}' for row, (label, _) in enumerate(patterns, 1)]
        heading = '\n'.join([heading, *row_labels])
    for row, (_, field) in enumerate(patterns):
        limit = np.max(np.abs(field)) if symmetric_limits else 0.
        for axis in range(count):
            viewer.isec(count*row+axis)
            viewer.solid(vertices, triangles, cz=True, cdata=field[:, axis],
                         shade='linear', hold=False)
            if wires:
                # Use the ordinary solid entry point for static wire objects.
                from ifigure.widgets.book_viewer import BookViewer
                for xyz, edges in wires:
                    BookViewer.solid(viewer, xyz, edges, facecolor='k', edgecolor='k',
                                     draw_last=True, hold=True)
            if limit > 0:
                viewer.clim(-limit, limit)
            viewer.cbar()
            if main_viewer is not None:
                setup_figure(viewer, main_viewer, view_only=True)
    viewer.suptitle(heading)
    return viewer
