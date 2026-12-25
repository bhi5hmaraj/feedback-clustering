// The whole way through the web app, in Chromium. test_browser.py starts it:
//   node browser.cjs URL desktop|phone [folder for pictures]
const assert = require('node:assert/strict');
const { chromium, devices } = require('playwright');

const [url, size, pictures] = process.argv.slice(2);
const isPhone = size === 'phone';
const CSV = `text,code,city
"Good coffee, but the service was slow",1,Pune
The coffee is great,2,Goa
"<img src=x onerror=""window.hacked=1"">slow slow service",3,Pune
Staff is friendly,4,Goa
Great coffee and friendly staff,5,Pune
,6,Goa
`;

(async () => {
  const browser = await chromium.launch(process.env.E2E_CHROMIUM_PATH ? { executablePath: process.env.E2E_CHROMIUM_PATH } : {});
  const problems = [];

  async function person() {
    const context = await browser.newContext(isPhone ? devices['iPhone 13'] : { viewport: { width: 1280, height: 800 } });
    const page = await context.newPage();
    page.setDefaultTimeout(15_000);
    page.on('pageerror', e => problems.push(`error in a page: ${e.message}`));
    page.on('dialog', d => (d.type() === 'prompt' ? d.accept(d.message().split(': ')[1]) : d.accept()));
    return page;
  }
  // Each picture is also a check: no page scrolls sideways, and no text ran as HTML.
  let shot = 0;
  async function look(page, name) {
    const wide = await page.evaluate(() => [document.documentElement.scrollWidth, innerWidth, window.hacked]);
    assert.ok(wide[0] <= wide[1], `${name} scrolls sideways: ${wide}`);
    assert.equal(wide[2], undefined, `${name} ran a text as HTML`);
    if (pictures) await page.screenshot({ path: `${pictures}/${size}-${String(++shot).padStart(2, '0')}-${name}.png` });
  }
  const menu = async page => { if (isPhone) await page.locator('#menu').click(); };
  const go = async (page, name) => { await menu(page); await page.locator('#side').getByRole('link', { name, exact: true }).click(); };
  const pick = async (page, name) => { await menu(page); await page.locator('#themes').getByRole('button', { name }).click(); };
  const themeNames = page => page.locator('#themes button span').allTextContents();

  // Sign in.
  const me = await person();
  await me.goto(url);
  await me.getByLabel('User').fill(process.env.APP_USER);
  await me.getByLabel('Password').fill('a wrong password');
  await me.getByRole('button', { name: 'Sign in' }).click();
  await me.getByText('Wrong name or password').waitFor();
  await look(me, 'sign-in');
  await me.getByLabel('User').fill(process.env.APP_USER);
  await me.getByLabel('Password').fill(process.env.APP_PASSWORD);
  await me.getByRole('button', { name: 'Sign in' }).click();

  // A new project, and a file in it.
  await me.getByLabel('Name').fill(`Cafe ${size}`);
  await me.getByLabel('What the texts are').fill('reviews of a cafe');
  await look(me, 'projects');
  await me.getByRole('button', { name: 'Create project' }).click();
  await me.waitForURL('**/data');
  await me.getByText('No texts yet').waitFor();
  await me.getByLabel('File').setInputFiles({ name: 'reviews.csv', mimeType: 'text/csv', buffer: Buffer.from(CSV) });
  await me.getByText('6 rows. These are the first 5.').waitFor();
  assert.equal(await me.getByLabel('Column with the text').inputValue(), 'text');
  await me.getByLabel('Column with the id').selectOption('code');
  await look(me, 'upload');
  await me.getByRole('button', { name: 'Save the texts' }).click();
  await me.getByText('Saved 5 texts, and left out 1 row').waitFor();
  await look(me, 'data');

  // A run.
  await go(me, 'New run');
  await me.getByText(/5 texts, about 6 LLM calls/).waitFor();
  assert.equal(await me.getByLabel('What the texts are').inputValue(), 'reviews of a cafe');
  await me.getByRole('textbox', { name: 'Name' }).fill('First run');
  await me.getByLabel('Most themes').fill('3');
  await look(me, 'new-run');
  await me.getByRole('button', { name: 'Start the run' }).click();
  await me.waitForURL(/\/p\/[^/]+\/$/);
  await me.locator('#list .row').first().waitFor({ timeout: 30_000 });
  assert.equal(await me.locator('#list .row').count(), 5);
  await look(me, 'run');

  // A note, which stays.
  await me.locator('#list .row').filter({ hasText: 'The coffee is great' }).click();
  await me.getByLabel('Note', { exact: true }).fill('Ask for the name of the beans');
  await me.getByText('Saved', { exact: true }).waitFor();
  await look(me, 'note');
  await me.reload();
  await me.locator('#list .row').filter({ hasText: 'The coffee is great' }).click();
  assert.equal(await me.getByLabel('Note', { exact: true }).inputValue(), 'Ask for the name of the beans');

  // Move a point, rename a theme, merge it.
  const labels = await me.locator('#body select option').allTextContents();
  const now = await me.locator('#body select').inputValue();
  assert.equal(labels.at(-1), 'OTHER');
  assert.ok(labels.length >= 3, 'the run has at least two themes');
  const other = labels.find(l => l !== now && l !== 'OTHER');
  await me.locator('#body select').selectOption(other);
  await me.getByText(`Moved to ${other}.`).waitFor();
  assert.equal(await me.locator('#body select').inputValue(), other);
  await me.getByRole('button', { name: 'Close the details' }).click();
  await pick(me, other);
  await me.getByRole('button', { name: 'Edit theme' }).click();
  await me.locator('#body').getByLabel('Name').fill('My own name');
  await look(me, 'edit-theme');
  await me.getByRole('button', { name: 'Save' }).click();
  await me.getByText('Saved.', { exact: true }).waitFor();
  assert.ok((await themeNames(me)).includes('My own name'));
  assert.equal(await me.locator('#title').textContent(), 'My own name');
  await me.getByRole('button', { name: 'Edit theme' }).click();
  const into = await me.getByLabel('Merge into').inputValue();
  await me.getByRole('button', { name: 'Merge' }).click();
  await me.getByText(`Merged into ${into}.`).waitFor();
  assert.ok(!(await themeNames(me)).includes('My own name'));

  if (!isPhone) {  // the keyboard
    await me.keyboard.press('/');
    await me.keyboard.type('friendly');
    await me.waitForFunction(() => document.querySelectorAll('#list .row').length < 5);
    await me.keyboard.press('Escape');
    await me.keyboard.press('j');
    assert.equal(await me.locator('#panel').isVisible(), true);
  }

  // A run that splits each text into its points.
  await go(me, 'New run');
  await me.getByRole('textbox', { name: 'Name' }).fill('Points');
  await me.getByText('First split each text').click();
  await me.getByText(/5 texts, about 12 LLM calls/).waitFor();
  await me.getByRole('button', { name: 'Start the run' }).click();
  await me.waitForURL(/\/p\/[^/]+\/$/);
  await me.locator('#list .row').first().waitFor({ timeout: 30_000 });
  await pick(me, 'Original texts');
  assert.equal(await me.locator('#list .row').count(), 5);
  await pick(me, 'All points');
  await me.locator('#list .row').first().click();
  await me.getByText('Original text', { exact: true }).waitFor();
  await me.getByRole('button', { name: 'Close the details' }).click();
  await me.getByRole('button', { name: 'Run details' }).click();
  await me.getByText('5 texts gave').waitFor();
  await look(me, 'points');
  await me.getByRole('button', { name: 'Delete this run' }).click();
  await me.getByText('First run ›').waitFor({ state: 'attached' });

  // A second person takes an invite, and can only read.
  await go(me, 'Settings');
  await me.getByLabel('Who it is for').fill('Sam');
  await me.getByRole('button', { name: 'Make an invite link' }).click();
  const link = await me.locator('#link pre').textContent();
  await look(me, 'settings');
  const sam = await person();
  await sam.goto(link);
  await sam.getByText(`Join Cafe ${size} as viewer`).waitFor();
  await look(sam, 'invite');
  await sam.getByLabel('Name').first().fill(`Sam ${size}`);
  await sam.getByLabel('Password, 12').fill('a password for sam');
  await sam.getByRole('button', { name: 'Create my account and join' }).click();
  await sam.locator('#list .row').filter({ hasText: 'The coffee is great' }).click();
  const note = sam.getByLabel('Note', { exact: true });
  assert.equal(await note.inputValue(), 'Ask for the name of the beans');
  assert.equal(await note.isEditable(), false);
  assert.equal(await sam.locator('#body select').count(), 0);
  await look(sam, 'viewer');
  await sam.getByRole('button', { name: 'Close the details' }).click();
  await pick(sam, into);
  assert.equal(await sam.getByRole('button', { name: 'Edit theme' }).isVisible(), false);
  assert.equal(await sam.locator('#side a[href=new]').count(), 0);
  await go(sam, 'Data');
  await sam.getByText('reviews', { exact: true }).waitFor();
  assert.equal(await sam.getByText('Add a file').isVisible(), false);
  assert.equal(await sam.getByRole('button', { name: 'Delete' }).count(), 0);
  await go(sam, 'Settings');
  await sam.getByText(`Sam ${size} (you)`).waitFor();
  assert.equal(await sam.getByText('API keys').isVisible(), false);
  assert.equal((await sam.goto(link)).status(), 404);  // it was for one person

  // A key for an agent, shown once.
  await me.reload();
  await me.locator('#key').getByLabel('Name').fill('Claude Code');
  await me.getByRole('button', { name: 'Make a key' }).click();
  assert.match(await me.locator('#secret pre').first().textContent(), /^fck_[\w-]{43}$/);
  assert.match(await me.locator('#secret pre').last().textContent(), /^claude mcp add .*\/mcp --header "Authorization: Bearer fck_/);
  await me.getByText(`Sam ${size}`, { exact: true }).waitFor();
  await look(me, 'key');

  // The dataset takes its run with it.
  await go(me, 'Data');
  const asked = me.waitForEvent('dialog');
  await me.getByRole('button', { name: 'Delete' }).click();
  assert.match((await asked).message(), /Its 5 texts, their notes and 1 run go with it/);
  await me.getByText('Deleted "reviews" and 1 run.').waitFor();
  await go(me, 'Settings');
  await me.getByRole('button', { name: 'Delete the project' }).click();
  await me.getByText('No projects yet').waitFor();
  await menu(me);
  await me.getByRole('button', { name: 'Sign out' }).click();
  await me.getByRole('button', { name: 'Sign in' }).waitFor();

  assert.deepEqual(problems, []);
  await browser.close();
  console.log(`${size}: the whole way works`);
})().catch(e => { console.error(e); process.exit(1); });
