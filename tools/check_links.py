#!/usr/bin/env python3
"""Check every internal link and #anchor in the built site.

    bundle exec jekyll build --baseurl /machine-learning
    python3 tools/check_links.py _site /machine-learning

Reports links to pages that do not exist and #fragments that match no id on the
target page. External links are not fetched.
"""
import html.parser
import os
import sys
import urllib.parse


class Collector(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.links = set(), []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if 'id' in a:
            self.ids.add(a['id'])
        if tag == 'a' and a.get('href'):
            self.links.append(a['href'])


def main(site, base):
    pages = {}
    for root, _, files in os.walk(site):
        for f in files:
            if f.endswith('.html'):
                p = os.path.join(root, f)
                c = Collector()
                c.feed(open(p, encoding='utf-8').read())
                pages[os.path.relpath(p, site)] = c
    bad = 0
    for page, c in sorted(pages.items()):
        for href in c.links:
            u = urllib.parse.urlparse(href)
            if u.scheme in ('http', 'https', 'mailto') or href.startswith('//'):
                continue
            path = u.path
            if path.startswith(base):
                path = path[len(base):]
            if path.startswith('/'):
                target = path.lstrip('/')
            elif path == '':
                target = page
            else:
                target = os.path.normpath(os.path.join(os.path.dirname(page), path))
            if target == '' or target.endswith('/'):
                target = os.path.join(target, 'index.html')
            if not target.endswith('.html'):
                if os.path.exists(os.path.join(site, target)):
                    continue
                if target + '.html' in pages:
                    target += '.html'
            if target not in pages:
                if not os.path.exists(os.path.join(site, target)):
                    print(f"{page}: missing page {href}")
                    bad += 1
                continue
            frag = urllib.parse.unquote(u.fragment)
            if frag and frag not in pages[target].ids:
                print(f"{page}: missing anchor {href}")
                bad += 1
    print(f"{len(pages)} pages checked, {bad} broken internal links")
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '_site', sys.argv[2] if len(sys.argv) > 2 else '/machine-learning')
