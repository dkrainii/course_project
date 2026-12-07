// Tailwind build for Kolos (`npm run build:css` -> static/css/tailwind.css, which is committed).
// Colors are semantic tokens defined as RGB channels in static/css/app.css, so one class works in both themes.
const v = (name) => `rgb(var(${name}) / <alpha-value>)`;

module.exports = {
  // Every place a class name can be written: templates, page scripts, and Python that renders HTML.
  content: ['./templates/**/*.html', './static/js/**/*.js', './*.py'],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        /* Semantic tokens — switch with the theme (see static/css/app.css) */
        canvas: v('--canvas'),
        surface: { DEFAULT: v('--surface'), 2: v('--surface-2') },
        line: v('--line'),
        field: v('--field'),
        rule: v('--rule-2'),
        fg: { DEFAULT: v('--fg'), muted: v('--fg-muted'), subtle: v('--fg-subtle') },
        primary: { DEFAULT: v('--primary'), strong: v('--primary-strong') },
        'on-primary': v('--on-primary'),
        link: v('--link'),
        energy: v('--energy'),
        'on-energy': v('--on-energy'),
        error: v('--error'),
        chrome: v('--chrome'),
        'on-chrome': { DEFAULT: v('--on-chrome'), muted: v('--on-chrome-muted') },
        /* Figures: kcal in ink, the macros a ramp on the ink hue (see static/css/app.css) */
        kcal: v('--kcal'), protein: v('--protein'), fat: v('--fat'), carbs: v('--carbs'), track: v('--track'), plate: v('--plate'),
      },
      fontFamily: {
        sans: ['var(--font-body)'],
        display: ['var(--font-display)'],
        mono: ['var(--font-outlier)'],
      },
      /* Three weights in use: body 400 and 500, display 800 */
      fontWeight: { normal: '400', medium: '500', semibold: '500', bold: '800', extrabold: '800' },
      borderRadius: {
        DEFAULT: 'var(--radius-card)', sm: '2px', md: 'var(--radius-card)', lg: 'var(--radius-card)',
        xl: 'var(--radius-card)', '2xl': 'var(--radius-card)', '3xl': 'var(--radius-card)', card: 'var(--radius-card)',
      },
      boxShadow: {
        card: 'var(--shadow-card)',
        float: 'var(--shadow-float)',
      },
    },
  },
};
